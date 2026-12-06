"""Targeted regression tests for clustering, cross-fitted xppi, pilot CI coverage,
item-equal-weighted reliability ceiling, and MNAR Manski bounds."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from metaaudit import estimators as E
from metaaudit.analysis import audit_sim, law
from metaaudit.analysis.advanced import logit, xppi


def test_ppi_pp_cluster_restores_coverage_under_cluster_sampling():
    """Under prompt-level cluster SRS-WOR with ICC > 0, naive item SE undercovers while ppi_pp_cluster holds nominal."""
    rng = np.random.default_rng(101)
    C = 1200  # prompts
    M = 4     # responses per prompt (strong cluster correlation)
    N = C * M
    c_ids = np.repeat(np.arange(C), M)
    # Generate strongly clustered binary defects with clustered residuals (ICC_resid > 0.35)
    p_c = rng.beta(0.35, 1.4, size=C)
    y = (rng.random(N) < np.repeat(p_c, M)).astype(float)
    f = np.clip(0.35 * y + rng.normal(0.10, 0.25, N), 0.0, 1.0)
    theta = float(y.mean())
    f_bar = float(f.mean())

    m_sample = 60  # 60 prompts -> 240 items
    reps = 400
    cov_naive, cov_hajek, cov_ht = 0, 0, 0
    for _ in range(reps):
        chosen_c = rng.choice(C, m_sample, replace=False)
        mask = np.isin(c_ids, chosen_c)
        r_naive = E.ppi_pp(y[mask], f[mask], f[~mask], alpha=0.1, design="finite")
        r_haj = E.ppi_pp_cluster(y[mask], f[mask], c_ids[mask], f_bar, N, C, alpha=0.1, method="hajek")
        r_ht = E.ppi_pp_cluster(y[mask], f[mask], c_ids[mask], f_bar, N, C, alpha=0.1, method="ht")
        cov_naive += int(r_naive["lo"] <= theta <= r_naive["hi"])
        cov_hajek += int(r_haj["lo"] <= theta <= r_haj["hi"])
        cov_ht += int(r_ht["lo"] <= theta <= r_ht["hi"])
    assert cov_naive / reps < 0.84
    assert cov_hajek / reps >= 0.87
    assert cov_ht / reps >= 0.87


def test_xppi_power_tuned_small_n_and_no_runtime_warnings():
    """Power-tuned cluster-grouped xppi must remain valid on rare defects and emit zero RuntimeWarnings."""
    rng = np.random.default_rng(202)
    N = 3000
    y = (rng.random(N) < 0.05).astype(float)
    f = np.clip(0.65 * y + rng.normal(0.03, 0.15, N), 1e-6, 1 - 1e-6)
    X = np.c_[logit(f), rng.normal(size=(N, 3))]
    cids = np.repeat(np.arange(N // 2), 2)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", RuntimeWarning)
        ests, ses = [], []
        for _ in range(200):
            idx = rng.choice(N, 60, replace=False)
            e, se = xppi(y, X, idx, rng, cluster_id=cids, f_anchor=f)
            ests.append(e)
            ses.append(se)
        runtime_warns = [x for x in w if issubclass(x.category, RuntimeWarning)]
        assert len(runtime_warns) == 0

    ests_a, ses_a = np.array(ests), np.array(ses)
    # Unbiased & valid 90% coverage
    assert abs(ests_a.mean() - y.mean()) < 0.01
    t_c = audit_sim.t_crit(0.1, 59)
    cov = float(np.mean(np.abs(ests_a - y.mean()) <= t_c * ses_a))
    assert cov >= 0.85


def test_pilot_ess_ci_sandwich_beats_naive_fisher_z_on_discrete_binary():
    """On discrete high-rho binary data, sandwich Fisher-z must achieve far better coverage than naive BN Fisher-z."""
    rng = np.random.default_rng(303)
    N = 10000
    y = (rng.random(N) < 0.16).astype(float)
    # Discrete binary high-rho proxy (rho ~ 0.85, high kurtosis -> naive BN Fisher-z severely undercovers!)
    f = np.where(y == 1, (rng.random(N) < 0.85).astype(float), (rng.random(N) < 0.02).astype(float))
    rho_true = float(np.corrcoef(y, f)[0, 1])
    M_true = 1.0 / (1.0 - rho_true ** 2)

    cov_if, cov_naive = 0, 0
    reps = 300
    for _ in range(reps):
        idx = rng.choice(N, 150, replace=False)
        res = law.pilot_ess_ci(y[idx], f[idx], alpha=0.10, B=0)
        cov_if += int(res["M_lo"] <= M_true <= res["M_hi"])
        cov_naive += int(res["M_lo_bn"] <= M_true <= res["M_hi_bn"])

    assert cov_if / reps >= 0.82
    assert cov_if / reps > cov_naive / reps + 0.15


def test_reliability_ceiling_item_equal_weighting_fixes_adaptive_k_bias():
    """When disagreeing items get k=5 annotators and agreeing items get k=3, item-equal-weighted r1 > pair-weighted."""
    rng = np.random.default_rng(404)
    rows = []
    for i in range(600):
        true = int(rng.integers(0, 5))
        # Draw 3 initial ratings
        r3 = [int(np.clip(true + rng.choice([-1, 0, 0, 0, 1]), 0, 4)) for _ in range(3)]
        # Adaptive adjudication: add 2 more noisy ratings ONLY when initial 3 disagree
        if len(set(r3)) > 1:
            r = r3 + [int(np.clip(true + rng.choice([-2, -1, 0, 1, 2]), 0, 4)) for _ in range(2)]
        else:
            r = r3
        for a_idx, val in enumerate(r):
            rows.append({"item_key": i, "annotator": a_idx, "attribute": "helpfulness", "rating": val})
    df = pd.DataFrame(rows)
    res = law.reliability_ceiling(df, "helpfulness", 1)
    assert res["available"] is True
    assert res["harmonic_mean_annotators"] < res["mean_annotators"]
    # Pair-weighted legacy downweights agreeing k=3 items (3 pairs) vs disagreeing k=5 items (10 pairs)
    assert res["binary"]["r1_single_annotator"] > res["binary"]["r1_pair_weighted_legacy"] + 0.03


def test_manski_binary_bounds_exact_math():
    """Exact verification of Manski [worst, best] bounds against closed-form values."""
    # Example matching v3 deepseek-v4-flash-thinking math counts
    tp, fp, tn, fn, y_u, c_u = 3042, 60, 17320, 486, 359, 95
    b = law.manski_binary_bounds(tp, fp, tn, fn, y_u, c_u)
    assert b["precision_manski_lo"] == pytest.approx(3042 / (3042 + 60 + 95), rel=1e-9)
    assert b["precision_manski_hi"] == pytest.approx((3042 + 359) / (3042 + 60 + 359), rel=1e-9)
    assert b["recall_manski_lo"] == pytest.approx(3042 / (3042 + 486 + 359), rel=1e-9)
    assert b["recall_manski_hi"] == pytest.approx((3042 + 359) / (3042 + 486 + 359), rel=1e-9)
    assert b["accuracy_manski_lo"] == pytest.approx((3042 + 17320) / (tp + fp + tn + fn + y_u + c_u), rel=1e-9)
    assert b["accuracy_manski_hi"] == pytest.approx((3042 + 17320 + y_u + c_u) / (tp + fp + tn + fn + y_u + c_u), rel=1e-9)
