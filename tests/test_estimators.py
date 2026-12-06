import numpy as np
import pytest

from metaaudit import estimators as E
from metaaudit.analysis.audit_sim import _ppi_pp_fast, simulate, summarize


def pop(N=4000, seed=0, prev=0.15):
    rng = np.random.default_rng(seed)
    y = (rng.random(N) < prev).astype(float)
    f = 1 / (1 + np.exp(-(np.where(y == 1, 1.5, -1.5) + rng.normal(0, 1.0, N))))
    return y, f, rng


def test_fast_ppi_matches_reference():
    y, f, rng = pop()
    idx = rng.choice(len(y), 150, replace=False)
    mask = np.zeros(len(y), bool)
    mask[idx] = True
    for design in ["finite", "superpop"]:
        ref = E.ppi_pp(y[idx], f[idx], f[~mask], 0.1, design=design)
        est, se, lam = _ppi_pp_fast(y[idx], f[idx], f.sum(), (f * f).sum(), len(y), design=design)
        assert est == pytest.approx(ref["est"], rel=1e-9)
        assert se == pytest.approx(ref["se"], rel=1e-9)
        assert lam == pytest.approx(ref["lam"], rel=1e-9)


def test_lambda_zero_equals_classical_point_estimate():
    y, f, rng = pop()
    idx = rng.choice(len(y), 100, replace=False)
    mask = np.zeros(len(y), bool)
    mask[idx] = True
    r = E.ppi_pp(y[idx], f[idx], f[~mask], 0.1, lam=0.0)
    assert r["est"] == pytest.approx(y[idx].mean())


def test_perfect_judge_gives_tiny_interval():
    rng = np.random.default_rng(1)
    y = (rng.random(3000) < 0.2).astype(float)
    idx = rng.choice(3000, 100, replace=False)
    mask = np.zeros(3000, bool)
    mask[idx] = True
    r = E.ppi(y[idx], y[idx], y[~mask], 0.1)                  # vanilla PPI with a perfect judge
    assert r["hi"] - r["lo"] < 1e-6 and r["est"] == pytest.approx(y.mean())
    r2 = E.ppi_pp(y[idx], y[idx], y[~mask], 0.1)               # finite-population PPI++: lambda = 1, exact
    assert r2["hi"] - r2["lo"] < 1e-6
    r3 = E.ppi_pp(y[idx], y[idx], y[~mask], 0.1, design="superpop")   # superpopulation variance: conservative
    assert r3["hi"] - r3["lo"] > 1e-3


def test_coverage_near_nominal_and_judge_only_invalid():
    y, f, rng = pop(seed=3)
    f_biased = np.clip(f * 0.6, 0, 1)    # systematically under-reports defects
    sim = simulate(y, f_biased, [200], 1500, 0.1, 4, rng)
    cov = sim.groupby("estimator").covered.mean()
    for est in ["ppi", "ppi_pp", "ppi_pp_superpop", "classical_wilson", "strat_ppi_pp"]:
        assert cov[est] >= 0.86, (est, cov[est])
    assert cov["judge_only"] < 0.2


def test_informative_judge_shrinks_intervals():
    y, f, rng = pop(seed=4)
    s = summarize(simulate(y, f, [200], 300, 0.1, 4, rng), 0.1, rng, B=50)
    r = s.set_index("estimator")
    assert r.loc["ppi_pp", "ess_ratio"] > 1.2
    assert r.loc["ppi_pp", "mean_width"] < r.loc["classical", "mean_width"]


def test_uninformative_judge_does_not_hurt_ppi_pp():
    rng = np.random.default_rng(5)
    y = (rng.random(4000) < 0.15).astype(float)
    f = rng.random(4000)
    s = summarize(simulate(y, f, [200], 400, 0.1, 1, rng, ["classical", "ppi", "ppi_pp"]), 0.1, rng, B=50).set_index("estimator")
    assert s.loc["ppi_pp", "mean_width"] <= s.loc["classical", "mean_width"] * 1.05
    assert s.loc["ppi", "mean_width"] > s.loc["classical", "mean_width"]   # vanilla PPI pays for noise


def test_neyman_allocation_sums_and_minimum():
    y, f, _ = pop()
    st = E.make_strata(f, 4)
    alloc = E.neyman_allocation(f, st, 200)
    assert alloc.sum() == 200 and (alloc >= 8).all()


def test_stratified_reference_estimator_runs():
    y, f, rng = pop()
    st = E.make_strata(f, 4)
    idx = E.stratified_sample(st, E.neyman_allocation(f, st, 200), rng)
    r = E.stratified(y, f, st, idx, 0.1, use_judge=True)
    assert r["lo"] < r["est"] < r["hi"]
