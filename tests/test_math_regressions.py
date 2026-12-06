"""Targeted analytical and Monte-Carlo regression tests for Task 2 mathematical corrections.

Each test directly verifies a bug fixed from v4-original-baseline:
  1. ppi_pp(..., design="superpop") Angelopoulos Formulation A (no spurious (N_u/N)^2 double-FPC)
  2. sequential_oc fixed accumulator + exact WoR remaining-pool centering & WR sufficient stats
  3. ec_upper exact 1-term SRS-WOR Studentized Edgeworth formula & boundary guards
  4. dorner.py Theorems 15-16 domain guards, cluster-grouped recalibrate, FPC breakeven & n_for_half_width
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metaaudit import estimators as E
from metaaudit.analysis import audit_sim, certification, dorner
from metaaudit.analysis.advanced import sequential_oc


# ------------------------------------------------------------------ 1. superpop PPI++
def test_ppi_pp_superpop_exact_formulation_a_no_double_fpc():
    """At lambda=0, superpop SE must equal sqrt(s_y^2 / n); at lambda=1 with y=f, se == sqrt(s_f_unlab^2 / N_u)."""
    rng = np.random.default_rng(42)
    n, n_u = 100, 100  # N_u / N = 0.5 -> old buggy formula shrunk variance by (N_u/N)^2 = 0.25 (SE by 0.5)!
    y_lab = rng.normal(0.3, 1.0, size=n)
    f_lab = y_lab.copy()
    f_unlab = rng.normal(0.3, 1.0, size=n_u)

    # lambda = 0: must match classical superpopulation SE exactly
    r0 = E.ppi_pp(y_lab, f_lab, f_unlab, alpha=0.1, lam=0.0, design="superpop")
    assert r0["est"] == pytest.approx(y_lab.mean(), rel=1e-12)
    assert r0["se"] == pytest.approx(np.sqrt(np.var(y_lab, ddof=1) / n), rel=1e-12)

    # lambda = 1, y == f (zero residual variance): SE must be sqrt(s_f_unlab^2 / N_u), NOT 0.5 * sqrt(...)
    r1 = E.ppi_pp(y_lab, f_lab, f_unlab, alpha=0.1, lam=1.0, design="superpop")
    expected_se = float(np.sqrt(np.var(f_unlab, ddof=1) / n_u))
    assert r1["est"] == pytest.approx(f_unlab.mean(), rel=1e-12)
    assert r1["se"] == pytest.approx(expected_se, rel=1e-12)
    # Explicitly assert it is NOT halved by the old buggy (N_u / N) factor
    assert abs(r1["se"] - 0.5 * expected_se) > 0.3 * expected_se


def test_ppi_pp_superpop_fast_matches_reference_even_with_smoothing():
    rng = np.random.default_rng(7)
    N, n = 400, 80
    y = (rng.random(N) < 0.08).astype(float)
    f = np.clip(0.5 * y + rng.normal(0.1, 0.25, N), 0.0, 1.0)
    idx = rng.choice(N, n, replace=False)
    mask = np.zeros(N, bool)
    mask[idx] = True
    ref = E.ppi_pp(y[idx], f[idx], f[~mask], alpha=0.1, design="superpop")
    est, se, lam = audit_sim._ppi_pp_fast(y[idx], f[idx], f.sum(), (f * f).sum(), N, design="superpop")
    assert est == pytest.approx(ref["est"], rel=1e-10)
    assert se == pytest.approx(ref["se"], rel=1e-10)
    assert lam == pytest.approx(ref["lam"], rel=1e-10)
    # Smoothed version must keep f_unlab variance unchanged (only adds pseudo-labels to labeled sample)
    est_s, se_s, _ = audit_sim._ppi_pp_smoothed(y[idx], f[idx], f.sum(), (f * f).sum(), N, design="superpop")
    assert est_s == pytest.approx(est, rel=1e-10)
    assert se_s >= se - 1e-12


# ------------------------------------------------------------------ 2. sequential_oc betting
def test_sequential_wor_and_wr_validity_and_power_recovery():
    """Fixed accumulator + exact WoR remaining-pool centering must beat classical_betting at high rho."""
    rng = np.random.default_rng(11)
    N = 4000
    y = (rng.random(N) < 0.20).astype(int)
    # High-rho judge (rho ~ 0.90) where old buggy accumulator catastrophically wasted audits
    f = np.where(y == 1, rng.uniform(0.78, 0.98, N), rng.uniform(0.02, 0.22, N))

    for mode in ("wor", "wr"):
        oc = sequential_oc(y, f, tau=0.15, batch_size=600, p_grid=[0.10, 0.15, 0.25],
                           reps=120, max_n=600, alpha=0.1, rng=rng, sampling=mode)
        ppi = oc[oc.method == "ppi_betting"].set_index("p_true")
        cl = oc[oc.method == "classical_betting"].set_index("p_true")
        # Type-I control at boundary and above
        assert ppi.loc[0.15, "p_certify"] <= 0.15
        assert ppi.loc[0.25, "p_certify"] <= 0.03
        # Strong power + strict audit reduction over classical betting at p=0.10
        assert ppi.loc[0.10, "p_certify"] >= 0.90
        assert ppi.loc[0.10, "mean_audits"] < 0.70 * cl.loc[0.10, "mean_audits"]
        if mode == "wor":
            assert (ppi["mean_audits"] <= 600.0 + 1e-9).all()


# ------------------------------------------------------------------ 3. SRS-WOR Edgeworth ec_upper
def test_ec_upper_exact_srs_wor_formula_and_guards():
    """Verify exact 1-term Studentized SRS-WOR Edgeworth formula at f=0 and f=0.5, plus guards."""
    rng = np.random.default_rng(3)
    resid = (rng.random(100) < 0.10).astype(float) - 0.05
    n = len(resid)
    est = float(resid.mean())
    z1 = 1.2815515655446004
    m = resid - resid.mean()
    g_hat = float((m ** 3).mean() / (m ** 2).mean() ** 1.5)

    # f = 0 (infinite population)
    se0 = float(resid.std(ddof=1) / np.sqrt(n))
    expected_f0 = est + se0 * (z1 + g_hat * (2.0 * z1 ** 2 + 1.0) / (6.0 * np.sqrt(n)))
    assert certification.ec_upper(est, se0, resid, z1, N=None) == pytest.approx(expected_f0, rel=1e-12)

    # f = 0.5 (N = 2*n): (1 - 2f) == 0, while exact formula retains (2 - f)*z1^2 = 1.5*z1^2
    f = 0.5
    se_half = float(np.sqrt(1.0 - f) * resid.std(ddof=1) / np.sqrt(n))
    expected_fhalf = est + se_half * (z1 + g_hat * ((2.0 - f) * z1 ** 2 + (1.0 - 2.0 * f)) / (6.0 * np.sqrt(n) * np.sqrt(1.0 - f)))
    got_fhalf = certification.ec_upper(est, se_half, resid, z1, N=2 * n)
    assert got_fhalf == pytest.approx(expected_fhalf, rel=1e-12)
    assert got_fhalf > est + z1 * se_half  # positive skewness raises upper bound even at f=0.5!

    # Boundary guards
    assert certification.ec_upper(0.1, 0.0, resid, z1, N=200) == pytest.approx(0.1)
    assert certification.ec_upper(0.1, 0.02, np.array([0.0, 1.0]), z1, N=200) == pytest.approx(0.1 + z1 * 0.02)
    assert certification.ec_upper(0.1, 0.02, resid, z1, N=n) == pytest.approx(0.1 + z1 * 0.02)


# ------------------------------------------------------------------ 4. Dorner guards, cluster recalibrate, FPC
def test_dorner_theorem_domain_guards():
    rng = np.random.default_rng(19)
    # Construct a cell with b < 0.5 (generator accuracy 30%): bound_binary must be NaN
    y = (rng.random(1000) < 0.70).astype(float)
    f = np.clip(0.8 * y + 0.1, 0, 1)
    s_low_b = dorner.cell_stats(y, f, (f > 0.5).astype(float), rng)
    assert np.isnan(s_low_b["bound_binary"])

    # Construct a very weak judge on b ~ 0.65: bound_soft_thm15 & bound_binary must be NaN
    y2 = (rng.random(2000) < 0.35).astype(float)
    f2 = rng.random(2000)  # uninformative -> eps_s ~ 1.30 >= 1.0
    s_weak = dorner.cell_stats(y2, f2, (f2 > 0.5).astype(float), rng)
    assert np.isnan(s_weak["bound_soft_thm15"])
    assert np.isnan(s_weak["bound_binary"])
    # Explicitly exercise bound_soft NaN branch when eps_soft > 2*b (e.g. b ~ 0.30, uninformative -> eps_s ~ 0.60/0.70 > 2*b)
    y3 = (rng.random(2000) < 0.70).astype(float)
    f3 = rng.random(2000)
    s_oob = dorner.cell_stats(y3, f3, (f3 > 0.5).astype(float), rng)
    assert np.isnan(s_oob["bound_soft"])


def test_dorner_recalibrate_cluster_grouped_no_leakage():
    """Duplicate cluster observations must stay in the same fold so recalibrate cannot memorize cluster IDs."""
    rng = np.random.default_rng(5)
    n_clusters = 80
    # Each cluster has 4 identical f values and identical y; with random (unclustered) split, isotonic could leak
    cids = np.repeat(np.arange(n_clusters), 4)
    y_c = (rng.random(n_clusters) < 0.3).astype(float)
    f_c = rng.random(n_clusters)
    y = np.repeat(y_c, 4)
    f = np.repeat(f_c, 4)
    R = dorner.recalibrate(y, f, rng, folds=2, clusters=cids)
    assert len(R) == len(y)
    assert np.all(np.isfinite(R))
    # Every observation in the same cluster received the exact same out-of-fold prediction
    for c in range(n_clusters):
        vals = R[cids == c]
        assert np.allclose(vals, vals[0])


def test_n_for_half_width_fpc_and_judge_only_nan():
    df = pd.DataFrame([
        {"estimator": "classical", "n": 200, "mean_width": 0.08},
        {"estimator": "ppi_pp", "n": 200, "mean_width": 0.04},
        {"estimator": "judge_only", "n": 200, "mean_width": 0.001},
    ])
    # Infinite population
    inf_n = audit_sim.n_for_half_width(df, 0.02, N=None)
    assert np.isnan(inf_n["judge_only"])
    # For half_width=0.04 at n=200 -> to reach 0.02 (half the half-width), need 4x audits = 800
    assert inf_n["classical"] == pytest.approx(800.0, rel=1e-9)
    assert inf_n["ppi_pp"] == pytest.approx(200.0, rel=1e-9)

    # Finite population N=1000: FPC inversion reduces n_needed strictly below infinite-pop n_0
    fin_n = audit_sim.n_for_half_width(df, 0.02, N=1000)
    assert np.isnan(fin_n["judge_only"])
    assert fin_n["classical"] < inf_n["classical"]
    assert fin_n["classical"] <= 1000
