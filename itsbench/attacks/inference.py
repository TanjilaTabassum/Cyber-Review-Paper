"""Attacks on what an aggregate reveals about one vehicle.

Membership inference (output): a strong adversary knows every other
vehicle's report in the window and must decide whether a target vehicle
also reported. It compares the released count with the known count and
guesses "present" if the difference exceeds 1/2. Against an exact
aggregate this succeeds every time; against a DP release its accuracy is
bounded by the noise. The attack is run empirically: for each window the
target is included or excluded by a fair coin, and the guess is scored.

Input exposure: the share of inputs that the curious aggregator or the
eavesdropper learns exactly, read from each scheme's views.
"""
from __future__ import annotations

import numpy as np

from ..schemes.base import AggResult, Scheme


def membership_trial(scheme: Scheme, speeds: np.ndarray, positions: np.ndarray,
                     rng: np.random.Generator) -> tuple[bool, bool] | None:
    """One trial. Returns (truth, guess) or None if the window was not released.

    The target is the first vehicle of the window; the rest are known.
    """
    if len(speeds) < 2:
        return None
    present = bool(rng.random() < 0.5)
    sp = speeds if present else speeds[1:]
    pos = positions if present else positions[1:]
    res = scheme.aggregate(sp, pos, rng)
    if not np.isfinite(res.count_est):
        return None
    # Membership means "the target's report is in the release". If the scheme
    # dropped some inputs, the adversary knows which of the others made it
    # in (the survivor list is public in secure aggregation).
    m = len(sp)
    included = set(range(m)) if res.included is None else set(res.included)
    truth = present and (0 in included)
    others = included - {0} if present else included
    guess = (res.count_est - len(others)) > 0.5
    return truth, bool(guess)


def exposure(res: AggResult, n: int) -> tuple[float, float]:
    """(share exposed to aggregator, share exposed to eavesdropper)."""
    if n == 0:
        return float("nan"), float("nan")
    agg = sum(v is not None for v in res.aggregator_view.values()) / n
    eav = len(res.exposed_to_eavesdropper) / n
    return agg, eav
