"""Benchmark runner.

    python -m itsbench.run --config configs/benchmark.yaml --jobs 4

For every seed it loads the SUMO traces, places RSUs, and then:

1. runs each scheme configuration on every RSU-window and records utility,
   overhead, input exposure and membership-inference accuracy;
2. for each pseudonym rotation interval, assigns pseudonyms and runs the
   linkage attack at each adversary coverage level;
3. for each DP scheme and rotation interval, accumulates RDP per true
   vehicle and per pseudonym and reports the resulting epsilon.

Every number is written in long format (one row per seed, setting and
metric) so that `itsbench.summarize` can add means and 95% confidence
intervals. Runs on synthetic mobility are written to results_test/ with
source=synthetic and must not be reported.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

from . import reports
from .accounting import Ledger
from .attacks.inference import exposure, membership_trial
from .attacks.linkage import link_pseudonyms, overheard
from .schemes import make


def expand(grid: dict) -> list[dict]:
    """{'a': [1, 2], 'b': 3} -> [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]"""
    keys = list(grid)
    vals = [v if isinstance(v, list) else [v] for v in grid.values()]
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def load_traces(cfg: dict, seed: int) -> pd.DataFrame:
    sc = cfg["scenario"]
    if sc["source"] == "sumo":
        path = sc["fcd"].format(seed=seed)
        cache = path + ".pkl"
        if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(path):
            return pd.read_pickle(cache)
        df = reports.load_fcd(path, sc.get("step_s", 1.0))
        df.to_pickle(cache)
        return df
    if sc["source"] == "synthetic":
        return reports.synthetic_grid(sc.get("vehicles", 60), sc.get("duration_s", 900),
                                      rng=np.random.default_rng(seed))
    raise ValueError(f"unknown scenario source {sc['source']!r}")


def run_seed(cfg: dict, seed: int) -> list[dict]:
    rows: list[dict] = []
    base = dict(seed=seed, source=cfg["scenario"]["source"])

    def emit(**kw):
        rows.append({**base, **kw})

    raw = load_traces(cfg, seed)
    rsus = reports.grid_rsus(raw, cfg["rsu"]["spacing_m"])
    cov = reports.assign_rsu(raw, rsus, cfg["rsu"]["radius_m"])
    window_s = cfg["window_s"]
    delta = cfg["accounting"]["delta"]

    # ---------------- 1. schemes on RSU-windows (independent of pseudonyms)
    tmp = cov.assign(pid=cov.vid)
    win = reports.windows(tmp, window_s)
    groups = [g for _, g in win.groupby(["w", "rsu"])]
    mia_every = max(1, len(groups) // cfg["attacks"]["membership_trials"])
    dp_windows: dict[str, list] = {}

    for spec in cfg["schemes"]:
        for params in expand(spec.get("params", {})):
            sname = spec["name"]
            tag = sname + json.dumps(params, sort_keys=True)
            scheme = make(sname, **params)
            rng = np.random.default_rng(
                [seed, int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)])
            err_s, err_c, err_m = [], [], []
            failed = 0
            msgs = byts = cpu = 0.0
            exp_agg, exp_eav, n_inputs = 0.0, 0.0, 0
            mia = []
            vmax = params.get("vmax")
            t_start = time.perf_counter()
            for k, g in enumerate(groups):
                sp = g.speed.to_numpy()
                pos = g[["x", "y"]].to_numpy()
                res = scheme.aggregate(sp, pos, rng)
                msgs += res.overhead.messages
                byts += res.overhead.bytes
                cpu += res.overhead.cpu_s
                a, e = exposure(res, len(sp))
                exp_agg += a * len(sp)
                exp_eav += e * len(sp)
                n_inputs += len(sp)
                if not np.isfinite(res.sum_est):
                    failed += 1
                else:
                    err_s.append(res.sum_est - sp.sum())
                    err_c.append(res.count_est - len(sp))
                    m_est = res.sum_est / max(res.count_est, 1.0)
                    if vmax is not None:
                        # Post-processing to the valid range: free under DP
                        # and needed because a noisy count near 0 makes the
                        # ratio explode.
                        m_est = min(max(m_est, 0.0), vmax)
                    err_m.append(m_est - sp.mean())
                if scheme.formal_dp:
                    wkeys = list(zip(g.w, g.rsu, g.vid))
                    dp_windows.setdefault(tag, []).append((wkeys, res.rdp))
                if k % mia_every == 0:
                    tr = membership_trial(scheme, sp, pos, rng)
                    if tr is not None:
                        mia.append(tr[0] == tr[1])
            err_m = np.asarray(err_m)
            common = dict(stage="aggregation", scheme=sname, params=json.dumps(params))
            metrics = {
                "mean_speed_mae": np.mean(np.abs(err_m)) if len(err_m) else np.nan,
                "mean_speed_rmse": np.sqrt(np.mean(err_m ** 2)) if len(err_m) else np.nan,
                "sum_mae": np.mean(np.abs(err_s)) if err_s else np.nan,
                "count_mae": np.mean(np.abs(err_c)) if err_c else np.nan,
                "failed_window_rate": failed / len(groups),
                "bytes_per_report": byts / n_inputs,
                "messages_per_report": msgs / n_inputs,
                "cpu_ms_per_window": 1000 * cpu / len(groups),
                "rounds": res.overhead.rounds,
                "exposed_to_aggregator": exp_agg / n_inputs,
                "exposed_to_eavesdropper": exp_eav / n_inputs,
                "membership_accuracy": np.mean(mia) if mia else np.nan,
                "wall_s": time.perf_counter() - t_start,
            }
            for m, v in metrics.items():
                emit(**common, metric=m, value=float(v))

    # ---------------- 2 and 3. pseudonyms: linkage and cumulative accounting
    for pol in expand(cfg["pseudonym"]):
        policy = reports.PseudonymPolicy(pol["rotation_s"], pol.get("silent_s", 0.0))
        prng = np.random.default_rng([seed, int(pol["rotation_s"] * 1000),
                                      int(pol.get("silent_s", 0) * 1000)])
        pseud = reports.apply_pseudonyms(cov, policy, prng)
        ptag = json.dumps(pol, sort_keys=True)

        for frac in cfg["attacks"]["linker_coverage"]:
            n_cov = max(1, int(round(frac * len(rsus))))
            covered = set(prng.choice(len(rsus), n_cov, replace=False).tolist())
            for gate in cfg["attacks"]["gate_m"]:
                lr = link_pseudonyms(overheard(pseud, covered),
                                     cfg["attacks"]["max_gap_s"], gate)
                common = dict(stage="linkage", scheme="none", params=ptag,
                              coverage=frac, gate_m=gate)
                for m in ("link_precision", "link_recall", "traceability",
                          "links_made", "true_changes"):
                    emit(**common, metric=m, value=float(getattr(lr, m)))

        # Pseudonym in force for each (window, rsu, vehicle).
        pw = reports.windows(pseud, window_s)[["w", "rsu", "vid", "pid"]]
        pid_of = {(r.w, r.rsu, r.vid): r.pid for r in pw.itertuples()}
        for tag, recs in dp_windows.items():
            by_veh, by_pid = Ledger(), Ledger()
            for wkeys, rdp in recs:
                for key in wkeys:
                    p = pid_of.get(key)
                    if p is None:              # vehicle silent in this window
                        continue
                    by_veh.charge(int(key[2]), rdp)
                    by_pid.charge(int(p), rdp)
            ev = np.array(list(by_veh.epsilons(delta).values()))
            ep = np.array(list(by_pid.epsilons(delta).values()))
            # Per vehicle: the largest budget a per-pseudonym ledger shows.
            pid_to_vid = dict(zip(pw.pid, pw.vid))
            worst_pid = pd.Series(by_pid.epsilons(delta)).groupby(
                lambda p: pid_to_vid[p]).max()
            veh = pd.Series(by_veh.epsilons(delta))
            ratio = (veh.loc[worst_pid.index] / worst_pid).to_numpy()
            common = dict(stage="accounting", scheme=tag.split("{")[0],
                          params=tag[len(tag.split("{")[0]):], pseudonym=ptag)
            for m, v in {
                "eps_vehicle_median": np.median(ev), "eps_vehicle_p95": np.percentile(ev, 95),
                "eps_vehicle_max": ev.max(),
                "eps_pseudonym_median": np.median(ep), "eps_pseudonym_p95": np.percentile(ep, 95),
                "eps_pseudonym_max": ep.max(),
                "understatement_ratio_median": np.median(ratio),
                "releases_per_vehicle_median": np.median(list(by_veh.releases.values())),
            }.items():
                emit(**common, metric=m, value=float(v))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--seeds", type=int, help="override number of seeds")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    seeds = list(range(a.seeds or cfg["seeds"]))
    src = cfg["scenario"]["source"]
    # Test runs (synthetic mobility, or a config marked test: true) never go
    # to results/, so nothing from a code check can end up in the paper.
    is_test = src != "sumo" or cfg.get("test", False)
    out_root = "results_test" if is_test else "results"
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + os.path.splitext(os.path.basename(a.config))[0]
    out = os.path.join(out_root, run_id)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    rows = []
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            for r in ex.map(run_seed, [cfg] * len(seeds), seeds):
                rows += r
    else:
        for s in seeds:
            rows += run_seed(cfg, s)
            print(f"seed {s} done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "rows.csv"), index=False)
    print(f"wrote {len(rows)} rows to {out}/rows.csv")
    if is_test:
        print("NOTE: test run. These numbers are for checking the code only.")


if __name__ == "__main__":
    main()
