"""Federated GRU on the multi-day scenario: train on some days, test on others.

    python -m itsbench.fl.day --config configs/fl_day.yaml --jobs 3 --pilot

One client = one vehicle. One round per `round_s`, days in order. The server
clips each update, adds Gaussian noise (client-level DP) and applies Adam.
Epsilon is tracked per true vehicle and per pseudonym.
The `seed` column is a training repeat (initialisation and noise), so the
confidence intervals do not cover variation between traffic days.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from .. import reports
from ..accounting import Ledger, gaussian_rdp

DAY_OFFSET = 600_000  # seconds; keeps rounds and vehicles of different days apart


class SpeedGRU(nn.Module):
    """Predicts the change from the last speed sample (scaled units)."""

    def __init__(self, hidden: int):
        super().__init__()
        self.gru = nn.GRU(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        out, _ = self.gru(x)
        return x[:, -1, 0] + self.head(out[:, -1]).squeeze(-1)


def load_days(cfg: dict) -> pd.DataFrame:
    """All days in one frame, restricted to RSU coverage."""
    parts, next_vid = [], 0
    for d in cfg["train_days"] + cfg["test_days"]:
        df = reports.load_fcd(cfg["fcd"].format(day=d), cfg["fl"]["sample_s"])
        rsus = reports.grid_rsus(df, cfg["rsu"]["spacing_m"])
        df = reports.assign_rsu(df, rsus, cfg["rsu"]["radius_m"])
        df = df.assign(t=df.t + d * DAY_OFFSET, vid=df.vid + next_vid, day=d)
        next_vid = int(df.vid.max()) + 1
        parts.append(df)
        print(f"loaded day {d}: {df.vid.nunique()} vehicles", flush=True)
    return pd.concat(parts, ignore_index=True)


def client_sequences(df: pd.DataFrame, round_s: float, sample_s: float,
                     seq_len: int, vmax: float) -> dict:
    """{(round, vid): (X, y)}. A sequence never crosses a gap in coverage."""
    d = df.sort_values(["vid", "t"])
    vid, t = d.vid.to_numpy(), d.t.to_numpy()
    s = (np.clip(d.speed.to_numpy(), 0, vmax) / vmax).astype(np.float32)
    i = np.arange(seq_len, len(d))
    i = i[(vid[i] == vid[i - seq_len]) & (np.abs(t[i] - t[i - seq_len] - seq_len * sample_s) < 1e-6)]
    X = torch.from_numpy(s[i[:, None] + np.arange(-seq_len, 0)])[..., None]
    y = torch.from_numpy(s[i])
    keys = pd.DataFrame({"r": (t[i] // round_s).astype(np.int64), "v": vid[i]})
    return {(int(r), int(v)): (X[idx], y[idx])
            for (r, v), idx in keys.groupby(["r", "v"]).indices.items()}


@lru_cache(maxsize=1)
def prepare(config_text: str):
    """Loaded once per worker process."""
    cfg = yaml.safe_load(config_text)
    p = cfg["fl"]
    cov = load_days(cfg)
    clients = client_sequences(cov, p["round_s"], p["sample_s"], p["seq_len"], p["vmax"])
    day_of = lambda r: int(r * p["round_s"] // DAY_OFFSET)
    train_keys = sorted(k for k in clients if day_of(k[0]) in cfg["train_days"])
    test_keys = [k for k in clients if day_of(k[0]) in cfg["test_days"]]
    return cov, clients, train_keys, test_keys


def train(clients: dict, keys: list, z: float, p: dict, seed: int) -> SpeedGRU:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1000)
    model = SpeedGRU(p["hidden"])
    theta = parameters_to_vector(model.parameters()).detach().clone()
    m1, m2 = torch.zeros_like(theta), torch.zeros_like(theta)
    by_round: dict[int, list] = {}
    for k in keys:
        by_round.setdefault(k[0], []).append(clients[k])
    t0 = time.time()
    for n, r in enumerate(sorted(by_round), 1):
        total = torch.zeros_like(theta)
        for x, y in by_round[r]:
            vector_to_parameters(theta.clone(), model.parameters())
            opt = torch.optim.SGD(model.parameters(), lr=p["local_lr"])
            for _ in range(p["local_steps"]):
                opt.zero_grad()
                nn.functional.mse_loss(model(x), y).backward()
                opt.step()
            delta = parameters_to_vector(model.parameters()).detach() - theta
            total += delta * min(1.0, p["clip"] / (float(delta.norm()) + 1e-12))
        if z > 0:
            total += torch.randn(total.shape, generator=gen) * (z * p["clip"])
        g = total / len(by_round[r])
        m1 = 0.9 * m1 + 0.1 * g
        m2 = 0.99 * m2 + 0.01 * g * g
        theta = theta + p["server_lr"] * (m1 / (1 - 0.9 ** n)) / ((m2 / (1 - 0.99 ** n)).sqrt() + 1e-3)
        if n % 100 == 0:
            print(f"  z={z} repeat={seed}: round {n}/{len(by_round)}, "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    vector_to_parameters(theta, model.parameters())
    return model


def evaluate(model, clients: dict, keys: list, vmax: float) -> tuple[float, float]:
    """(MAE, RMSE) in m/s. model=None gives persistence (repeat last sample)."""
    x = torch.cat([clients[k][0] for k in keys])
    y = torch.cat([clients[k][1] for k in keys])
    with torch.no_grad():
        if model is None:
            pred = x[:, -1, 0]
        else:
            pred = torch.cat([model(b) for b in x.split(8192)]).clamp(0, 1)
    err = (pred - y) * vmax
    return float(err.abs().mean()), float((err ** 2).mean().sqrt())


def accounting(participants: list, pseud: pd.DataFrame, round_s: float,
               z: float, delta: float) -> dict[str, float]:
    r = (pseud.t // round_s).astype(np.int64)
    last = pseud.assign(r=r).sort_values("t").groupby(["r", "vid"]).pid.last().to_dict()
    n_veh, n_pid, owner = {}, {}, {}
    for key in participants:
        pid = int(last[key])
        n_veh[key[1]] = n_veh.get(key[1], 0) + 1
        n_pid[pid] = n_pid.get(pid, 0) + 1
        owner[pid] = key[1]
    rdp = gaussian_rdp(z)

    def eps(counts: dict) -> pd.Series:
        cache, ledger = {}, {}
        for n in set(counts.values()):
            one = Ledger()
            one.charge(0, n * rdp)
            cache[n] = one.epsilons(delta)[0]
        for k, n in counts.items():
            ledger[k] = cache[n]
        return pd.Series(ledger)

    ev, ep = eps(n_veh), eps(n_pid)
    worst = ep.groupby(ep.index.map(owner)).max()
    return {
        "eps_vehicle_median": ev.median(), "eps_vehicle_p95": ev.quantile(0.95),
        "eps_vehicle_max": ev.max(),
        "eps_pseudonym_median": ep.median(), "eps_pseudonym_p95": ep.quantile(0.95),
        "eps_pseudonym_max": ep.max(),
        "understatement_ratio_median": float(np.median(ev.loc[worst.index] / worst)),
        "releases_per_vehicle_median": float(np.median(list(n_veh.values()))),
    }


def run_one(config_text: str, z: float, seed: int) -> list[dict]:
    torch.set_num_threads(1)
    cfg = yaml.safe_load(config_text)
    cov, clients, train_keys, test_keys = prepare(config_text)
    p = cfg["fl"]
    t0 = time.time()
    model = train(clients, train_keys, z, p, seed)
    mae, rmse = evaluate(model, clients, test_keys, p["vmax"])
    p_mae, p_rmse = evaluate(None, clients, test_keys, p["vmax"])
    base = dict(seed=seed, source="sumo_day", scheme="fl_dp",
                params=json.dumps({"noise_multiplier": z}))
    rows = [{**base, "stage": "fl_utility", "pseudonym": "", "metric": m, "value": float(v)}
            for m, v in {"speed_mae": mae, "speed_rmse": rmse, "persistence_mae": p_mae,
                         "persistence_rmse": p_rmse, "updates_total": len(train_keys),
                         "bytes_per_update": 4 * sum(q.numel() for q in model.parameters()),
                         "wall_s": time.time() - t0}.items()]
    # Epsilon depends only on participation counts, so one repeat is enough.
    if z > 0 and seed == 0:
        train_cov = cov[cov.day.isin(cfg["train_days"])]
        for rot in cfg["pseudonym"]["rotation_s"]:
            rng = np.random.default_rng([int(rot * 1000), 0])
            pseud = reports.apply_pseudonyms(train_cov, reports.PseudonymPolicy(rot), rng)
            res = accounting(train_keys, pseud, p["round_s"], z, cfg["accounting"]["delta"])
            rows += [{**base, "stage": "fl_accounting", "pseudonym": json.dumps({"rotation_s": rot}),
                      "metric": m, "value": float(v)} for m, v in res.items()]
    print(f"DONE z={z} repeat={seed}: MAE {mae:.3f} (persistence {p_mae:.3f}), "
          f"RMSE {rmse:.3f} ({p_rmse:.3f}), {(time.time() - t0) / 60:.1f} min", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--pilot", action="store_true", help="z = 0 and 1 only, one repeat")
    a = ap.parse_args()
    with open(a.config) as f:
        text = f.read()
    cfg = yaml.safe_load(text)
    zs = [0, 1.0] if a.pilot else cfg["fl"]["noise_multiplier"]
    tasks = [(z, s) for s in range(1 if a.pilot else cfg["repeats"]) for z in zs]
    out = os.path.join("results", time.strftime("%Y%m%d-%H%M%S") + "-fl_day")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w") as f:
        f.write(text)
    rows: list[dict] = []
    with ProcessPoolExecutor(a.jobs) as ex:
        futures = [ex.submit(run_one, text, z, s) for z, s in tasks]
        for fut in futures:
            rows += fut.result()
            pd.DataFrame(rows).to_csv(os.path.join(out, "rows.csv"), index=False)
    print(f"wrote {len(rows)} rows to {out}/rows.csv")


if __name__ == "__main__":
    main()