"""Correctness checks. These test the code, not the research question."""
import numpy as np
import pytest
from scipy import stats

from itsbench.accounting import ORDERS, Ledger, gaussian_rdp, rdp_to_dp
from itsbench.schemes import make
from itsbench.schemes.secagg import shamir_reconstruct, shamir_share

RNG = np.random.default_rng(1)


def window(n, spread=200.0):
    speeds = RNG.uniform(0, 30, n).round(2)
    pos = RNG.uniform(0, spread, (n, 2))
    return speeds, pos


def test_baseline_exact():
    s, p = window(20)
    r = make("baseline").aggregate(s, p, RNG)
    assert r.sum_est == pytest.approx(s.sum())
    assert r.count_est == 20


@pytest.mark.parametrize("n", [3, 7, 25])
def test_secagg_sum_exact_no_dropout(n):
    s, p = window(n)
    r = make("secagg", scale=100).aggregate(s, p, np.random.default_rng(n))
    assert r.sum_est == pytest.approx(s.sum(), abs=1e-6)
    assert r.count_est == n
    assert all(v is None for v in r.aggregator_view.values())


def test_secagg_dropout_recovery():
    s, p = window(20)
    rng = np.random.default_rng(5)
    sc = make("secagg", scale=100, dropout=0.3, threshold_frac=0.5)
    r = sc.aggregate(s, p, rng)
    # Replay the survivor draw to know who survived.
    rng2 = np.random.default_rng(5)
    surv = [u for u in range(20) if rng2.random() >= 0.3]
    assert r.delivered == len(surv)
    assert r.count_est == len(surv)
    assert r.sum_est == pytest.approx(s[surv].sum(), abs=1e-6)


def test_secagg_suppresses_tiny_windows():
    s, p = window(2)
    r = make("secagg").aggregate(s, p, RNG)
    assert np.isnan(r.sum_est)


def test_shamir_roundtrip():
    secret = int.from_bytes(b"\x07" * 32, "big")
    sh = shamir_share(secret, 10, 4)
    assert shamir_reconstruct(sh[3:7]) == secret
    assert shamir_reconstruct(sh[:3]) != secret


def test_smart_sum_exact_and_hides_inputs():
    s, p = window(30, spread=150)          # everyone within range
    r = make("smart", slices=3, range_m=300).aggregate(s, p, np.random.default_rng(2))
    assert r.sum_est == pytest.approx(s.sum(), abs=1e-6)
    assert r.count_est == 30
    assert all(v is None for v in r.aggregator_view.values())


def test_smart_isolated_vehicle_in_clear():
    s = np.array([10.0, 12.0, 14.0])
    p = np.array([[0, 0], [10, 0], [5000, 5000]])
    r = make("smart", slices=3, range_m=300).aggregate(s, p, RNG)
    assert r.aggregator_view[2] == 14.0
    assert r.sum_est == pytest.approx(36.0)


def test_smart_failed_window_on_loss():
    s, p = window(30, spread=150)
    r = make("smart", loss=0.9, max_retx=0).aggregate(s, p, np.random.default_rng(3))
    assert np.isnan(r.sum_est)


def test_central_dp_noise_scale():
    z, vmax = 2.0, 40.0
    sc = make("central_dp", noise_multiplier=z, vmax=vmax)
    s, p = window(15)
    rng = np.random.default_rng(4)
    res = [sc.aggregate(s, p, rng) for _ in range(4000)]
    sigma = z * np.sqrt(2) * vmax          # count weighted by w = vmax
    e_sum = np.array([r.sum_est for r in res]) - np.clip(s, 0, vmax).sum()
    e_cnt = np.array([r.count_est for r in res]) - 15
    assert e_sum.std() == pytest.approx(sigma, rel=0.05)
    assert e_cnt.std() == pytest.approx(sigma / vmax, rel=0.05)
    assert stats.normaltest(e_sum).pvalue > 1e-3


def test_central_dp_unweighted_count():
    z, vmax = 2.0, 40.0
    sc = make("central_dp", noise_multiplier=z, vmax=vmax, count_weight=1.0)
    s, p = window(15)
    rng = np.random.default_rng(5)
    e = np.array([sc.aggregate(s, p, rng).count_est - 15 for _ in range(4000)])
    assert e.std() == pytest.approx(z * np.sqrt(vmax ** 2 + 1), rel=0.05)


def test_rdp_gaussian_closed_form_and_composition():
    r = gaussian_rdp(1.0)
    assert r[np.isclose(ORDERS, 2.0)][0] == pytest.approx(1.0)
    led = Ledger()
    for _ in range(10):
        led.charge(0, r)
    assert led.rdp[0] == pytest.approx(10 * r)
    eps1, _ = rdp_to_dp(r, 1e-5)
    eps10, _ = rdp_to_dp(10 * r, 1e-5)
    assert eps1 < eps10 < 10 * eps1      # sublinear growth under RDP
