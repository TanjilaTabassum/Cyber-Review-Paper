"""Secure aggregation by pairwise masking (Bonawitz et al., 2017).

Implements the four-round protocol for the honest-but-curious server:

  Round 0  AdvertiseKeys   each vehicle sends two X25519 public keys
  Round 1  ShareKeys       each vehicle Shamir-shares its mask seed b_u and
                           its masking secret key s_u, encrypting each share
                           for its recipient with AES-GCM
  Round 2  MaskedInput     y_u = x_u + PRG(b_u) + sum_v +/-PRG(s_uv)  (mod 2^32)
                           vehicles drop out here with probability `dropout`
  Round 3  Unmasking       survivors reveal shares of b_u for survivors and of
                           s_v for dropped vehicles; the server removes masks

The active-adversary ConsistencyCheck round and signatures are omitted,
matching the paper's semi-honest variant. Each vehicle's input is the
vector [round(speed * scale), 1], so one run yields the sum and the count.

Real primitives are used throughout (X25519, AES-CTR as PRG, AES-GCM,
Shamir over GF(2^521 - 1)), so the measured CPU time and byte counts are
those of an actual implementation, not estimates. All parties run in one
process; network transfer is accounted for by the network simulator.
"""
from __future__ import annotations

import hashlib
import secrets
import time

import numpy as np
from cryptography.hazmat.primitives.asymmetric.x25519 import (X25519PrivateKey,
                                                              X25519PublicKey)
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.serialization import (Encoding,
                                                          PrivateFormat,
                                                          PublicFormat,
                                                          NoEncryption)

from .base import AggResult, Overhead, Scheme

PRIME = 2 ** 521 - 1                  # Mersenne prime field for Shamir
FIELD_BYTES = 66                      # ceil(521 / 8)
PK_BYTES = 32
MOD = 2 ** 32
DIM = 2                               # [scaled speed, 1]
GCM_OVERHEAD = 12 + 16


# ---------------------------------------------------------------- primitives
def _kdf(tag: bytes, secret: bytes) -> bytes:
    return hashlib.sha256(tag + secret).digest()[:16]


def prg(seed16: bytes, dim: int = DIM) -> np.ndarray:
    """AES-128-CTR keystream as a vector of uint32 masks."""
    enc = Cipher(algorithms.AES(seed16), modes.CTR(b"\x00" * 16)).encryptor()
    stream = enc.update(b"\x00" * (4 * dim)) + enc.finalize()
    return np.frombuffer(stream, dtype="<u4").astype(np.uint64)


def shamir_share(secret: int, n: int, t: int) -> list[tuple[int, int]]:
    """t-of-n shares at x = 1..n."""
    coeffs = [secret] + [secrets.randbelow(PRIME) for _ in range(t - 1)]
    shares = []
    for x in range(1, n + 1):
        y = 0
        for c in reversed(coeffs):
            y = (y * x + c) % PRIME
        shares.append((x, y))
    return shares


def shamir_reconstruct(shares: list[tuple[int, int]]) -> int:
    """Lagrange interpolation at 0."""
    secret = 0
    for i, (xi, yi) in enumerate(shares):
        num, den = 1, 1
        for j, (xj, _) in enumerate(shares):
            if i != j:
                num = (num * -xj) % PRIME
                den = (den * (xi - xj)) % PRIME
        secret = (secret + yi * num * pow(den, -1, PRIME)) % PRIME
    return secret


def _priv_bytes(k: X25519PrivateKey) -> bytes:
    return k.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())


def _pub_bytes(k: X25519PrivateKey) -> bytes:
    return k.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


# ---------------------------------------------------------------- scheme
class SecureAggregation(Scheme):
    name = "secagg"

    def __init__(self, scale: float = 100.0, threshold_frac: float = 0.5,
                 dropout: float = 0.0, min_clients: int = 3, **kw):
        super().__init__(scale=scale, threshold_frac=threshold_frac,
                         dropout=dropout, min_clients=min_clients, **kw)
        self.scale = float(scale)
        self.threshold_frac = float(threshold_frac)
        self.dropout = float(dropout)
        self.min_clients = int(min_clients)

    def threshold(self, n: int) -> int:
        return max(2, int(np.ceil(self.threshold_frac * n)))

    def aggregate(self, speeds, positions, rng):
        n = len(speeds)
        ov = Overhead(rounds=4)
        if n < self.min_clients:
            # Too few vehicles to hide any one of them: window suppressed.
            return AggResult(np.nan, np.nan, ov,
                             aggregator_view={i: None for i in range(n)}, delivered=0)
        t = self.threshold(n)
        t0 = time.perf_counter()
        x = np.column_stack([np.round(np.asarray(speeds) * self.scale),
                             np.ones(n)]).astype(np.uint64) % MOD

        # Round 0: AdvertiseKeys
        c_sk = [X25519PrivateKey.generate() for _ in range(n)]
        s_sk = [X25519PrivateKey.generate() for _ in range(n)]
        c_pk = [_pub_bytes(k) for k in c_sk]
        s_pk = [_pub_bytes(k) for k in s_sk]
        ov.messages += n + n                        # n uploads + n broadcasts
        ov.bytes += n * 2 * PK_BYTES + n * n * 2 * PK_BYTES

        # Round 1: ShareKeys
        b = [secrets.token_bytes(16) for _ in range(n)]
        b_shares = [shamir_share(int.from_bytes(bu, "big"), n, t) for bu in b]
        s_shares = [shamir_share(int.from_bytes(_priv_bytes(k), "big"), n, t) for k in s_sk]
        inbox: dict[int, dict[int, bytes]] = {v: {} for v in range(n)}
        for u in range(n):
            for v in range(n):
                if u == v:
                    continue
                key = _kdf(b"enc", c_sk[u].exchange(X25519PublicKey.from_public_bytes(c_pk[v])))
                pt = (u.to_bytes(4, "big") + v.to_bytes(4, "big")
                      + s_shares[u][v][1].to_bytes(FIELD_BYTES, "big")
                      + b_shares[u][v][1].to_bytes(FIELD_BYTES, "big"))
                nonce = secrets.token_bytes(12)
                inbox[v][u] = nonce + AESGCM(key).encrypt(nonce, pt, None)
        ct_len = 8 + 2 * FIELD_BYTES + GCM_OVERHEAD
        ov.messages += 2 * n                        # n uploads + n forwards
        ov.bytes += 2 * n * (n - 1) * ct_len

        # Round 2: MaskedInputCollection, with dropouts
        survivors = [u for u in range(n) if rng.random() >= self.dropout]
        y = {}
        for u in survivors:
            mask = prg(b[u])
            for v in range(n):
                if v == u:
                    continue
                s_uv = s_sk[u].exchange(X25519PublicKey.from_public_bytes(s_pk[v]))
                p = prg(_kdf(b"mask", s_uv))
                mask = (mask + p) % MOD if u > v else (mask + MOD - p) % MOD
            y[u] = (x[u] + mask) % MOD
        ov.messages += len(survivors)
        ov.bytes += len(survivors) * DIM * 4

        # Round 3: Unmasking
        dropped = [u for u in range(n) if u not in set(survivors)]
        n_resp = min(t, len(survivors))
        ov.messages += len(survivors) + n_resp      # survivor list + t share replies
        ov.bytes += (len(survivors) * 4 * len(survivors)
                     + n_resp * n * (FIELD_BYTES + 4))
        if len(survivors) < t:
            ov.cpu_s = time.perf_counter() - t0
            return AggResult(np.nan, np.nan, ov,
                             aggregator_view={i: None for i in range(n)}, delivered=0)

        # The first t survivors answer. Each decrypts the shares it received
        # and adds the share of its own secrets that it kept in Round 1.
        responders = survivors[:t]
        got_b: dict[int, list] = {u: [] for u in survivors}
        got_s: dict[int, list] = {u: [] for u in dropped}
        for v in responders:
            for u in range(n):
                if u == v:
                    s_share, b_share = s_shares[v][v][1], b_shares[v][v][1]
                else:
                    blob = inbox[v][u]
                    key = _kdf(b"enc", c_sk[v].exchange(
                        X25519PublicKey.from_public_bytes(c_pk[u])))
                    pt = AESGCM(key).decrypt(blob[:12], blob[12:], None)
                    s_share = int.from_bytes(pt[8:8 + FIELD_BYTES], "big")
                    b_share = int.from_bytes(pt[8 + FIELD_BYTES:], "big")
                if u in got_b:
                    got_b[u].append((v + 1, b_share))
                elif u in got_s:
                    got_s[u].append((v + 1, s_share))

        total = np.zeros(DIM, dtype=np.uint64)
        for u in survivors:
            total = (total + y[u]) % MOD
        for u in survivors:
            bu = shamir_reconstruct(got_b[u][:t]).to_bytes(16, "big")
            total = (total + MOD - prg(bu)) % MOD
        for u in dropped:
            s_bytes = shamir_reconstruct(got_s[u][:t]).to_bytes(32, "big")
            su = X25519PrivateKey.from_private_bytes(s_bytes)
            for v in survivors:
                p = prg(_kdf(b"mask", su.exchange(X25519PublicKey.from_public_bytes(s_pk[v]))))
                # survivor v added +p if v > u else -p; undo it
                total = (total + MOD - p) % MOD if v > u else (total + p) % MOD
        ov.cpu_s = time.perf_counter() - t0

        s_est = float(total[0]) / self.scale
        c_est = float(total[1])
        return AggResult(s_est, c_est, ov,
                         aggregator_view={i: None for i in range(n)},
                         exposed_to_eavesdropper=set(),
                         delivered=len(survivors), included=list(survivors))
