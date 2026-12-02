"""External linker: links pseudonyms across changes from overheard beacons.

The adversary hears 1 Hz beacons (pseudonym, position, speed, heading)
inside the RSU cells it covers. When a pseudonym falls silent and a new
one appears within `max_gap_s`, it predicts where the old one should be
(constant speed along its last heading) and solves a minimum-cost
assignment between ending and starting pseudonyms, rejecting pairs
farther apart than `gate_m`. Linked pseudonyms form attacker tracks.

This is a standard nearest-neighbour tracker; stronger trackers (for
example multi-hypothesis tracking) would raise the attack success, so the
numbers it produces are a lower bound on linkability.

Scores, computed against the hidden true vehicle ids:
  link_precision    correct links / links made
  link_recall       correct links / true pseudonym changes observed
  traceability      mean over vehicles of the longest share of that
                    vehicle's observed time followed by one attacker track
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


@dataclass
class LinkageResult:
    link_precision: float
    link_recall: float
    traceability: float
    links_made: int
    true_changes: int


def overheard(df: pd.DataFrame, covered_rsus: set[int] | None) -> pd.DataFrame:
    if covered_rsus is None:
        return df
    return df[df.rsu.isin(covered_rsus)]


def link_pseudonyms(obs: pd.DataFrame, max_gap_s: float = 10.0,
                    gate_m: float = 50.0) -> LinkageResult:
    """obs: beacons with columns t, pid, vid, x, y, speed, angle."""
    g = obs.sort_values("t").groupby("pid")
    first = g.first()
    last = g.last()
    t_first = g.t.min()
    t_last = g.t.max()

    starts = first.assign(t0=t_first).sort_values("t0")
    ends = last.assign(t1=t_last)
    end_t = ends.t1.to_numpy()
    end_ids = ends.index.to_numpy()
    order = np.argsort(end_t)
    end_t, end_ids = end_t[order], end_ids[order]

    used_end: set[int] = set()
    succ: dict[int, int] = {}
    for t0, batch in starts.groupby("t0"):
        lo = np.searchsorted(end_t, t0 - max_gap_s, side="left")
        hi = np.searchsorted(end_t, t0, side="left")
        cand = [e for e in end_ids[lo:hi] if e not in used_end]
        if not cand:
            continue
        E = ends.loc[cand]
        dt = t0 - E.t1.to_numpy()
        rad = np.radians(E.angle.to_numpy())
        px = E.x.to_numpy() + E.speed.to_numpy() * dt * np.sin(rad)
        py = E.y.to_numpy() + E.speed.to_numpy() * dt * np.cos(rad)
        bx, by = batch.x.to_numpy(), batch.y.to_numpy()
        cost = np.hypot(px[:, None] - bx[None, :], py[:, None] - by[None, :])
        big = 1e9
        cost_g = np.where(cost <= gate_m, cost, big)
        r, c = linear_sum_assignment(cost_g)
        for i, j in zip(r, c):
            if cost_g[i, j] < big:
                succ[int(cand[i])] = int(batch.index[j])
                used_end.add(int(cand[i]))

    pid_vid = first.vid
    correct = sum(int(pid_vid[a] == pid_vid[b]) for a, b in succ.items())

    # True changes visible to the adversary: consecutive pseudonyms of the
    # same vehicle, both overheard, with a gap no longer than max_gap_s.
    per_v = (pd.DataFrame({"vid": pid_vid, "t0": t_first, "t1": t_last})
               .sort_values(["vid", "t0"]))
    nxt_v = per_v.vid.shift(-1)
    gap = per_v.t0.shift(-1) - per_v.t1
    true_changes = int(((nxt_v == per_v.vid) & (gap > 0) & (gap <= max_gap_s)).sum())

    # Tracks: follow successor chains from pseudonyms with no predecessor.
    has_pred = set(succ.values())
    dur = (t_last - t_first + 1.0)
    covered: dict[int, float] = {}
    for p in first.index:
        if p in has_pred:
            continue
        chain = [int(p)]
        while chain[-1] in succ:
            chain.append(succ[chain[-1]])
        by_v: dict[int, float] = {}
        for q in chain:
            by_v[int(pid_vid[q])] = by_v.get(int(pid_vid[q]), 0.0) + float(dur[q])
        for v, d in by_v.items():
            covered[v] = max(covered.get(v, 0.0), d)
    total_v = pd.Series(dur.to_numpy(), index=pid_vid.to_numpy()).groupby(level=0).sum()
    trace = np.mean([covered.get(int(v), 0.0) / float(T) for v, T in total_v.items()])

    made = len(succ)
    return LinkageResult(
        link_precision=correct / made if made else float("nan"),
        link_recall=correct / true_changes if true_changes else float("nan"),
        traceability=float(trace),
        links_made=made,
        true_changes=true_changes,
    )
