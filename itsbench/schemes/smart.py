"""SMART: slice-mix-aggregate (He et al., 2007).

Each node cuts its reading into J slices, keeps one, and sends the other
J-1 to randomly chosen neighbours over pairwise-encrypted links. Each node
then adds what it kept to every slice it received and sends that mixed
value up to the aggregator. The sum of mixed values equals the sum of
readings, while no single mixed value reveals a reading.

Vehicular adaptation (documented assumption, not part of the original):
"neighbours" are the vehicles reporting to the same RSU in the same window
whose mean positions lie within radio range `range_m`; the RSU acts as the
aggregation-tree root, so each vehicle sends its mixed value one hop.
Slices are integers mod 2^32 (fixed point, `scale`), which makes the sum
exact and each slice uniformly random.

Privacy, following the paper's link-compromise model: an eavesdropper
holds each pairwise link key independently with probability `q`. A
vehicle's reading is exposed if every one of its outgoing and incoming
slice links is compromised (the mixed value itself is seen by the RSU). A
vehicle with no neighbour in range cannot slice and its reading reaches
the aggregator in the clear.

Packet loss: each message gets up to `max_retx` link-layer retransmissions,
all counted as overhead. Because slices are uniform mod 2^32, a message
lost after all retries corrupts the window's sum, so that window is
reported as failed rather than given a wrong value.
"""
from __future__ import annotations

import secrets
import time

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from scipy.spatial import cKDTree

from .base import AggResult, Overhead, Scheme

MOD = 2 ** 32
DIM = 2
SLICE_BYTES = 4 + DIM * 4 + 12 + 16   # sender id + payload + GCM nonce/tag


class Smart(Scheme):
    name = "smart"

    def __init__(self, slices: int = 3, range_m: float = 300.0, scale: float = 100.0,
                 link_compromise: float = 0.0, loss: float = 0.0, max_retx: int = 3, **kw):
        super().__init__(slices=slices, range_m=range_m, scale=scale,
                         link_compromise=link_compromise, loss=loss,
                         max_retx=max_retx, **kw)
        self.max_retx = int(max_retx)
        self.J = int(slices)
        self.range_m = float(range_m)
        self.scale = float(scale)
        self.q = float(link_compromise)
        self.loss = float(loss)

    def aggregate(self, speeds, positions, rng):
        n = len(speeds)
        ov = Overhead(rounds=2)
        t0 = time.perf_counter()
        x = np.column_stack([np.round(np.asarray(speeds) * self.scale),
                             np.ones(n)]).astype(np.uint64) % MOD
        nbrs = cKDTree(positions).query_ball_point(positions, self.range_m) if n else []
        kept = x.copy()
        received = np.zeros_like(x)
        out_links: list[list[int]] = [[] for _ in range(n)]
        in_links: list[list[int]] = [[] for _ in range(n)]
        cleartext: set[int] = set()
        failed = False

        for i in range(n):
            cand = [j for j in nbrs[i] if j != i]
            k = min(self.J - 1, len(cand))
            if k == 0:
                cleartext.add(i)
                continue
            targets = rng.choice(cand, size=k, replace=False)
            for j in targets:
                piece = rng.integers(0, MOD, DIM, dtype=np.uint64)
                kept[i] = (kept[i] + MOD - piece) % MOD
                # Real link encryption, for honest CPU and byte figures.
                key = secrets.token_bytes(16)
                nonce = secrets.token_bytes(12)
                AESGCM(key).encrypt(nonce, piece.astype("<u4").tobytes(), None)
                out_links[i].append(int(j))
                in_links[int(j)].append(i)
                if not self._send(ov, SLICE_BYTES, rng):
                    failed = True
                received[j] = (received[j] + piece) % MOD

        mixed = (kept + received) % MOD
        for i in range(n):
            if not self._send(ov, 4 + DIM * 4 + 12 + 16, rng):
                failed = True
        total = mixed.sum(axis=0) % MOD if n else np.zeros(DIM, np.uint64)
        ov.cpu_s = time.perf_counter() - t0
        if failed:
            # A lost slice or mixed value adds an unknown uniform term mod
            # 2^32, so the window's aggregate is unusable.
            return AggResult(np.nan, np.nan, ov,
                             aggregator_view={i: (float(speeds[i]) if i in cleartext else None)
                                              for i in range(n)},
                             exposed_to_eavesdropper=cleartext, delivered=0)

        # Exposure under link compromise.
        exposed = set(cleartext)
        if self.q > 0:
            for i in range(n):
                links = len(out_links[i]) + len(in_links[i])
                if links and np.all(rng.random(links) < self.q):
                    exposed.add(i)

        # Fixed-point wrap: values are non-negative and far below 2^31 / n.
        s_est = float(total[0]) / self.scale
        c_est = float(total[1])
        view = {i: (float(speeds[i]) if i in cleartext else None) for i in range(n)}
        return AggResult(s_est, c_est, ov, aggregator_view=view,
                         exposed_to_eavesdropper=exposed, delivered=n)

    def _send(self, ov: Overhead, nbytes: int, rng) -> bool:
        """One message with up to `max_retx` link-layer retransmissions."""
        for _ in range(1 + self.max_retx):
            ov.messages += 1
            ov.bytes += nbytes
            if rng.random() >= self.loss:
                return True
        return False
