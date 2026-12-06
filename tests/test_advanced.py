import numpy as np

from metaaudit.analysis.advanced import active_ppi, inclusion_probs, logit, sequential_oc, xppi
from metaaudit.analysis.audit_sim import simulate, summarize


def pop(N=8000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(N) < 0.15).astype(float)
    f1 = 1 / (1 + np.exp(-(np.where(y == 1, 1.2, -1.2) + rng.normal(0, 1.4, N))))
    f2 = 1 / (1 + np.exp(-(np.where(y == 1, 1.0, -1.0) + rng.normal(0, 1.4, N) - 1)))
    return y, f1, np.c_[logit(f1), logit(f2)], rng


def test_xppi_valid_and_ensemble_helps():
    y, f1, X, rng = pop()
    sim = simulate(y, f1, [200], 600, 0.1, 4, rng, estimators=["classical_wilson", "ppi_pp", "xppi_cal", "xppi_ens"], X=X)
    s = summarize(sim, 0.1, rng, B=50).set_index("estimator")
    assert s.loc["xppi_ens", "coverage"] > 0.86 and s.loc["xppi_cal", "coverage"] > 0.86
    assert s.loc["xppi_ens", "mean_width"] < s.loc["classical_wilson", "mean_width"]


def test_xppi_one_class_fold_fallback():
    rng = np.random.default_rng(1)
    y = np.zeros(1000)
    y[:5] = 1
    X = rng.normal(size=(1000, 2))
    e, se = xppi(y, X, rng.choice(1000, 40, replace=False), rng)
    assert np.isfinite(e) and se > 0


def test_inclusion_probs_sum_and_bounds():
    _, f1, _, _ = pop()
    pi = inclusion_probs(f1, 300)
    assert abs(pi.sum() - 300) < 1 and (pi <= 1).all() and (pi > 0).all()


def test_active_ppi_unbiased():
    y, f1, _, rng = pop(seed=2)
    pi = inclusion_probs(f1, 300)
    est = [active_ppi(y, f1, pi, rng)[0] for _ in range(800)]
    assert abs(np.mean(est) - y.mean()) < 0.004


def test_sequential_valid_and_decides():
    y, f1, _, rng = pop(N=12000, seed=3)
    oc = sequential_oc(y.astype(int), f1, 0.15, 1500, [0.05, 0.15, 0.30], 150, 1200, 0.1, rng)
    for m, g in oc.groupby("method"):
        g = g.set_index("p_true")
        assert g.loc[0.15, "p_certify"] <= 0.15            # type-I control at the boundary (MC slack)
        assert g.loc[0.30, "p_certify"] < 0.03
        assert g.loc[0.05, "p_certify"] > 0.9
