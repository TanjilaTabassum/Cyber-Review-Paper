"""No protection: vehicles send speeds in the clear to the aggregator."""
from __future__ import annotations

import time

import numpy as np

from .base import AggResult, Overhead, Scheme

REPORT_BYTES = 4 + 4  # float32 speed + 32-bit pseudonym reference


class Baseline(Scheme):
    name = "baseline"

    def aggregate(self, speeds, positions, rng):
        t0 = time.perf_counter()
        s = float(np.sum(speeds))
        n = len(speeds)
        cpu = time.perf_counter() - t0
        return AggResult(
            sum_est=s, count_est=float(n),
            overhead=Overhead(messages=n, bytes=n * REPORT_BYTES, cpu_s=cpu, rounds=1),
            aggregator_view={i: float(v) for i, v in enumerate(speeds)},
            exposed_to_eavesdropper=set(range(n)),
            delivered=n,
        )
