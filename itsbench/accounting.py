"""Rényi DP accounting for repeated releases (Mironov, 2017).

The accountant answers RQ4's formal side: how much privacy loss a vehicle
accumulates over many windows. It keeps two ledgers:

* per vehicle (ground truth): every release a vehicle contributed to,
  whatever pseudonym it used at the time;
* per pseudonym (what a system that resets its budget at each pseudonym
  change would believe).

The gap between the two shows how much a per-pseudonym budget understates
the true loss.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

# Rényi orders. Fractional orders near 1 matter for large noise.
ORDERS = np.concatenate([np.linspace(1.1, 10.9, 99), np.arange(11, 64), [128, 256, 512]])


def gaussian_rdp(noise_multiplier: float, orders: np.ndarray = ORDERS) -> np.ndarray:
    """RDP of the Gaussian mechanism with std = z * L2-sensitivity.

    eps(alpha) = alpha / (2 z^2)  (Mironov, 2017, Table II).
    """
    z = float(noise_multiplier)
    return orders / (2.0 * z * z)


def rdp_to_dp(rdp: np.ndarray, delta: float, orders: np.ndarray = ORDERS) -> tuple[float, float]:
    """Convert an RDP curve to (epsilon, delta)-DP; returns (epsilon, best order).

    Uses Mironov (2017), Proposition 3: eps = rdp(alpha) + log(1/delta)/(alpha-1).
    """
    eps = rdp + np.log(1.0 / delta) / (orders - 1.0)
    i = int(np.argmin(eps))
    return float(eps[i]), float(orders[i])


class Ledger:
    """Accumulates RDP per key (vehicle id or pseudonym id). Composition adds."""

    def __init__(self, orders: np.ndarray = ORDERS):
        self.orders = orders
        self.rdp: dict[int, np.ndarray] = defaultdict(lambda: np.zeros_like(orders))
        self.releases: dict[int, int] = defaultdict(int)

    def charge(self, key: int, rdp: np.ndarray) -> None:
        self.rdp[key] = self.rdp[key] + rdp
        self.releases[key] += 1

    def epsilons(self, delta: float) -> dict[int, float]:
        return {k: rdp_to_dp(v, delta, self.orders)[0] for k, v in self.rdp.items()}
