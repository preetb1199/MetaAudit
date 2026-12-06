import numpy as np
import pytest

from metaaudit import stats as S


def test_wilson_contains_p_and_bounds():
    lo, hi = S.wilson(5, 50)
    assert 0 <= lo < 0.1 < hi <= 1
    assert S.wilson(0, 10)[0] == 0.0


def test_qwk_perfect_and_chance():
    a = np.array([0, 1, 2, 3, 4] * 20)
    assert S.quadratic_weighted_kappa(a, a) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert abs(S.quadratic_weighted_kappa(a, rng.permutation(a))) < 0.2


def test_krippendorff_interval():
    m = np.array([[1, 2, 3, 4, np.nan], [1, 2, 3, 4, 2]], float)
    assert S.krippendorff_alpha_interval(m) == pytest.approx(1.0)


def test_mcnemar_and_holm_bh():
    assert S.mcnemar_exact(0, 0) == 1.0
    assert S.mcnemar_exact(0, 12) < 0.001
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    bh = S.benjamini_hochberg([0.01, 0.02, 0.5])
    assert bh[0] == pytest.approx(0.03) and bh[2] == pytest.approx(0.5)


def test_cluster_bootstrap_brackets_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(1, 1, 400)
    lo, hi = S.cluster_bootstrap(lambda i: x[i].mean(), 400, np.repeat(np.arange(200), 2), 300, rng)
    assert lo < 1.0 < hi or lo < x.mean() < hi
