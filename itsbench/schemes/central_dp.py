"""Central DP: the aggregator sees raw reports and releases Gaussian-noised sums.

Mechanism: the Gaussian mechanism (Dwork et al., 2006; Dwork and Roth,
2014) applied to two queries per RSU-window, the clipped speed sum and the
vehicle count. Each vehicle contributes at most one clipped value per
window. The count is released as w*count with weight w (default vmax), so
the L2 sensitivity of (sum, w*count) under add/remove of one vehicle is
sqrt(vmax^2 + w^2). With w = vmax both queries get the same relative
noise; with w = 1 the count gets noise of the size of the speed sum,
which makes per-window means useless in small cells. Dividing by w after
release is post-processing.

Trust: the aggregator is trusted. The curious-aggregator adversary
therefore sees every input exactly; DP protects only the released output.
Channel: vehicle-to-aggregator links are assumed encrypted with AES-GCM,
so an eavesdropper learns no input; the 28-byte nonce and tag are counted.
"""
from __future__ import annotations

import time

import numpy as np

from ..accounting import gaussian_rdp
from .base import AggResult, Overhead, Scheme
from .baseline import REPORT_BYTES

GCM_BYTES = 12 + 16  # AES-GCM nonce + tag


class CentralDP(Scheme):
    name = "central_dp"
    formal_dp = True

    def __init__(self, noise_multiplier: float, vmax: float,
                 count_weight: float | None = None, **kw):
        super().__init__(noise_multiplier=noise_multiplier, vmax=vmax,
                         count_weight=count_weight, **kw)
        self.z = float(noise_multiplier)
        self.vmax = float(vmax)
        self.w = float(count_weight) if count_weight is not None else self.vmax
        self.sensitivity = float(np.sqrt(self.vmax ** 2 + self.w ** 2))
        self.sigma = self.z * self.sensitivity

    def aggregate(self, speeds, positions, rng):
        t0 = time.perf_counter()
        clipped = np.clip(speeds, 0.0, self.vmax)
        s = float(clipped.sum()) + rng.normal(0.0, self.sigma)
        n = (self.w * len(clipped) + rng.normal(0.0, self.sigma)) / self.w
        cpu = time.perf_counter() - t0
        k = len(speeds)
        return AggResult(
            sum_est=s, count_est=n,
            overhead=Overhead(messages=k, bytes=k * (REPORT_BYTES + GCM_BYTES),
                              cpu_s=cpu, rounds=1),
            aggregator_view={i: float(v) for i, v in enumerate(speeds)},
            exposed_to_eavesdropper=set(),
            rdp=gaussian_rdp(self.z),
            delivered=k,
        )
