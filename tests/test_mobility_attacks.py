import pytest
import numpy as np
import pandas as pd

from itsbench.attacks.inference import membership_trial
from itsbench.attacks.linkage import link_pseudonyms
from itsbench.reports import (PseudonymPolicy, apply_pseudonyms, assign_rsu,
                              grid_rsus, synthetic_grid, windows)
from itsbench.schemes import make


def traces(rotation=60, silent=0, n=40, dur=600):
    rng = np.random.default_rng(0)
    df = synthetic_grid(n, dur, rng=rng)
    df = assign_rsu(df, grid_rsus(df, 500), 400)
    return apply_pseudonyms(df, PseudonymPolicy(rotation, silent), rng)


def test_pseudonyms_rotate_and_hide_identity():
    df = traces(rotation=60)
    per_v = df.groupby("vid").pid.nunique()
    assert (per_v > 1).mean() > 0.8
    # Each pseudonym belongs to exactly one vehicle.
    assert (df.groupby("pid").vid.nunique() == 1).all()


def test_silent_period_removes_samples():
    a, b = traces(60, 0), traces(60, 10)
    assert len(b) < len(a)


def test_one_report_per_vehicle_per_rsu_window():
    w = windows(traces(), 60)
    assert not w.duplicated(["w", "rsu", "vid"]).any()


def test_tracker_links_changes_without_silent_period():
    r = link_pseudonyms(traces(60, 0))
    assert r.true_changes > 0
    assert r.link_precision > 0.5


def test_silent_period_reduces_linkage():
    r0 = link_pseudonyms(traces(60, 0), max_gap_s=15)
    r1 = link_pseudonyms(traces(60, 10), max_gap_s=15)
    assert r1.link_recall <= r0.link_recall


def test_membership_exact_vs_dp():
    rng = np.random.default_rng(9)
    speeds = rng.uniform(0, 30, 10)
    pos = rng.uniform(0, 100, (10, 2))
    acc = {}
    for name, kw in [("baseline", {}), ("central_dp", dict(noise_multiplier=1.0, vmax=40))]:
        sc = make(name, **kw)
        trials = [membership_trial(sc, speeds, pos, rng) for _ in range(2000)]
        acc[name] = np.mean([t == g for t, g in trials if t is not None])
    assert acc["baseline"] == 1.0
    # Count-only attack with threshold 1/2 against Gaussian count noise of
    # std sigma_c succeeds with probability Phi(1 / (2 sigma_c)).
    from scipy.stats import norm
    sigma_c = make("central_dp", noise_multiplier=1.0, vmax=40).sigma / 40
    assert acc["central_dp"] == pytest.approx(norm.cdf(1 / (2 * sigma_c)), abs=0.03)


def test_membership_not_hidden_by_secagg_dropouts():
    # Dropouts do not protect the output: the survivor list is known, so an
    # exact aggregate still reveals whether the target's report is in it.
    rng = np.random.default_rng(3)
    s = make("secagg", dropout=0.3)
    sp = rng.uniform(5, 15, 8)
    pos = np.zeros((8, 2))
    trials = [membership_trial(s, sp, pos, rng) for _ in range(40)]
    trials = [t for t in trials if t is not None]
    assert trials and all(t[0] == t[1] for t in trials)


def test_dp_mean_error_is_bounded_after_clipping():
    from itsbench import run
    cfg = {"seeds": 1, "scenario": {"source": "synthetic", "vehicles": 20, "duration_s": 300},
           "rsu": {"spacing_m": 500, "radius_m": 400}, "window_s": 60,
           "accounting": {"delta": 1e-5},
           "pseudonym": {"rotation_s": [60], "silent_s": [0]},
           "attacks": {"membership_trials": 10, "linker_coverage": [1.0], "gate_m": [50], "max_gap_s": 15},
           "schemes": [{"name": "central_dp", "params": {"noise_multiplier": 4.0, "vmax": 40}}]}
    rows = run.run_seed(cfg, 0)
    mae = [r["value"] for r in rows if r.get("metric") == "mean_speed_mae"]
    assert mae and mae[0] <= 40
