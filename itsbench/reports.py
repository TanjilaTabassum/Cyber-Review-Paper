"""Vehicle reports: load SUMO FCD output, assign RSUs, rotate pseudonyms.

Pseudonyms and RSU coverage are applied after simulation, so one SUMO run
can be reused across every rotation interval and RSU layout in a sweep.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

COLUMNS = ["t", "vid", "x", "y", "speed", "angle"]


def load_fcd(path: str, step_s: float = 1.0) -> pd.DataFrame:
    """Parse a SUMO --fcd-output XML file into a DataFrame.

    Keeps one sample per vehicle every `step_s` seconds. Coordinates are
    SUMO network coordinates in metres (use --fcd-output.geo false).
    """
    from lxml import etree

    rows = []
    for _, ts in etree.iterparse(path, tag="timestep"):
        t = float(ts.get("time"))
        if step_s > 0 and abs(t / step_s - round(t / step_s)) > 1e-6:
            ts.clear()
            continue
        for v in ts.iterfind("vehicle"):
            rows.append((t, v.get("id"), float(v.get("x")), float(v.get("y")),
                         float(v.get("speed")), float(v.get("angle"))))
        ts.clear()
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["vid"] = df["vid"].astype("category").cat.codes.astype(np.int64)
    return df


def grid_rsus(df: pd.DataFrame, spacing_m: float) -> np.ndarray:
    """Place RSUs on a square grid covering the bounding box of the traces."""
    xs = np.arange(df.x.min() + spacing_m / 2, df.x.max() + spacing_m / 2, spacing_m)
    ys = np.arange(df.y.min() + spacing_m / 2, df.y.max() + spacing_m / 2, spacing_m)
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


def assign_rsu(df: pd.DataFrame, rsus: np.ndarray, radius_m: float) -> pd.DataFrame:
    """Attach each sample to its nearest RSU within radius; drop uncovered samples."""
    from scipy.spatial import cKDTree

    dist, idx = cKDTree(rsus).query(df[["x", "y"]].to_numpy())
    out = df.copy()
    out["rsu"] = np.where(dist <= radius_m, idx, -1)
    return out[out.rsu >= 0].reset_index(drop=True)


@dataclass
class PseudonymPolicy:
    """Periodic pseudonym change with an optional silent period.

    rotation_s: lifetime of one pseudonym.
    silent_s:   after a change the vehicle stays silent this long.
    jitter:     each vehicle's change times are offset by a random phase,
                so vehicles do not all change at once.
    """
    rotation_s: float
    silent_s: float = 0.0
    jitter: bool = True


def apply_pseudonyms(df: pd.DataFrame, policy: PseudonymPolicy,
                     rng: np.random.Generator) -> pd.DataFrame:
    """Add a `pid` column (pseudonym id) and drop samples in silent periods.

    The true vehicle id `vid` stays in the frame as ground truth for
    accounting and attack scoring; adversaries never receive it.
    """
    out = df.sort_values(["vid", "t"]).copy()
    vids = out.vid.to_numpy()
    n_veh = int(vids.max()) + 1
    phase = rng.uniform(0, policy.rotation_s, n_veh) if policy.jitter else np.zeros(n_veh)
    first_t = out.groupby("vid").t.transform("min").to_numpy()
    local_t = out.t.to_numpy() - first_t + phase[vids]
    epoch = np.floor(local_t / policy.rotation_s).astype(np.int64)
    in_epoch = local_t - epoch * policy.rotation_s
    keep = ~((epoch > 0) & (in_epoch < policy.silent_s))
    out["epoch"] = epoch
    out = out[keep]
    # Unlinkable ids: random relabelling of (vid, epoch) pairs.
    pairs = out[["vid", "epoch"]].drop_duplicates().reset_index(drop=True)
    pairs["pid"] = rng.permutation(len(pairs))
    out = out.merge(pairs, on=["vid", "epoch"], how="left")
    return out.sort_values(["t", "pid"]).reset_index(drop=True)


def windows(df: pd.DataFrame, window_s: float) -> pd.DataFrame:
    """One report per (window, rsu, vehicle): mean speed in that window.

    Each vehicle contributes at most one value per RSU-window, which fixes
    the per-window sensitivity used by the DP schemes.
    """
    out = df.copy()
    out["w"] = np.floor(out.t / window_s).astype(np.int64)
    agg = (out.groupby(["w", "rsu", "vid"], observed=True)
              .agg(pid=("pid", "first"), speed=("speed", "mean"),
                   x=("x", "mean"), y=("y", "mean"))
              .reset_index())
    return agg


def synthetic_grid(n_veh: int, duration_s: int, block_m: float = 200.0,
                   n_blocks: int = 10, rng: np.random.Generator | None = None) -> pd.DataFrame:
    """TEST-ONLY mobility: vehicles on a Manhattan grid with random turns.

    Used only by unit tests and smoke runs. Results from this source are
    tagged synthetic by the runner and must never be reported.
    """
    rng = rng or np.random.default_rng(0)
    size = block_m * n_blocks
    rows = []
    dirs = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
    for v in range(n_veh):
        pos = rng.integers(0, n_blocks + 1, 2) * block_m
        pos = pos.astype(float)
        d = dirs[rng.integers(4)]
        speed = rng.uniform(8, 16)
        start = int(rng.integers(0, max(1, duration_s // 3)))
        for t in range(start, duration_s):
            pos = pos + d * speed
            if np.any(pos < 0) or np.any(pos > size):
                pos = np.clip(pos, 0, size)
                d = -d
            on_x = abs(pos[0] / block_m - round(pos[0] / block_m)) * block_m < speed
            on_y = abs(pos[1] / block_m - round(pos[1] / block_m)) * block_m < speed
            if on_x and on_y and rng.random() < 0.3:
                pos = np.round(pos / block_m) * block_m
                d = dirs[rng.integers(4)]
            angle = float(np.degrees(np.arctan2(d[0], d[1])) % 360)
            rows.append((float(t), v, pos[0], pos[1], speed, angle))
    return pd.DataFrame(rows, columns=COLUMNS)
