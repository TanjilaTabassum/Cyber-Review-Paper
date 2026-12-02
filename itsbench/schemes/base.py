"""Common interface for the benchmarked schemes.

Every scheme aggregates the reports of one RSU-window: a vector of speeds,
one per vehicle present. It returns the released estimate (sum of speeds
and vehicle count), the communication and computation it cost, and the
views each adversary holds, which the attack modules score.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Overhead:
    messages: int = 0          # messages sent by all parties
    bytes: int = 0             # payload bytes, excluding lower-layer headers
    cpu_s: float = 0.0         # measured wall-clock compute time
    rounds: int = 0            # protocol rounds (latency proxy)

    def __iadd__(self, other: "Overhead") -> "Overhead":
        self.messages += other.messages
        self.bytes += other.bytes
        self.cpu_s += other.cpu_s
        self.rounds = max(self.rounds, other.rounds)
        return self


@dataclass
class AggResult:
    sum_est: float                    # released estimate of the sum of speeds
    count_est: float                  # released estimate of the vehicle count
    overhead: Overhead
    # What the honest-but-curious aggregator learns about each input,
    # keyed by the input's index in the window. None = learns nothing
    # beyond the output. A float = learns that input exactly.
    aggregator_view: dict[int, float | None] = field(default_factory=dict)
    # Inputs whose value an eavesdropper or colluding set can recover.
    exposed_to_eavesdropper: set[int] = field(default_factory=set)
    # Per-release RDP curve for this window (None = no formal DP guarantee).
    rdp: "np.ndarray | None" = None
    delivered: int = 0               # inputs that made it into the sum
    # Indices of the inputs included in the release, when not all of them
    # are (e.g. secure-aggregation dropouts). None = all inputs included.
    # The survivor list is visible to the server in Bonawitz et al. (2017).
    included: "list[int] | None" = None


class Scheme:
    """Base class. `params` comes from the YAML config."""
    name = "base"
    formal_dp = False

    def __init__(self, **params):
        self.params = params

    def aggregate(self, speeds: np.ndarray, positions: np.ndarray,
                  rng: np.random.Generator) -> AggResult:
        raise NotImplementedError
