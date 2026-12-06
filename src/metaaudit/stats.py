"""Statistical utilities: intervals, agreement coefficients, tests, multiplicity control."""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from scipy import stats as sps


def z_crit(alpha: float) -> float:
    return float(sps.norm.ppf(1 - alpha / 2))


def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    z = z_crit(alpha)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def quadratic_weighted_kappa(a: Sequence[int], b: Sequence[int], lo: int = 0, hi: int = 4) -> float:
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    k = hi - lo + 1
    obs = np.zeros((k, k))
    np.add.at(obs, (a - lo, b - lo), 1)
    if obs.sum() == 0:
        return float("nan")
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    den = (w * exp).sum()
    return float(1 - (w * obs).sum() / den) if den > 0 else float("nan")


def krippendorff_alpha_interval(matrix: np.ndarray) -> float:
    """Krippendorff's alpha (interval metric). matrix: raters x units, NaN = missing."""
    m = np.asarray(matrix, dtype=float)
    pairs_d, n_pairable = 0.0, 0
    values = []
    for u in range(m.shape[1]):
        col = m[:, u]
        col = col[~np.isnan(col)]
        if len(col) < 2:
            continue
        values.extend(col.tolist())
        mu = len(col)
        diff = (col[:, None] - col[None, :]) ** 2
        pairs_d += diff.sum() / (mu - 1)
        n_pairable += mu
    if n_pairable < 2:
        return float("nan")
    v = np.asarray(values)
    d_o = pairs_d / n_pairable
    d_e = ((v[:, None] - v[None, :]) ** 2).sum() / (n_pairable * (n_pairable - 1))
    return float(1 - d_o / d_e) if d_e > 0 else float("nan")


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    return float(sps.binomtest(min(b, c), n, 0.5).pvalue)


def holm(pvals: Sequence[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adj[idx] = running
    return adj.tolist()


def benjamini_hochberg(pvals: Sequence[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        prev = min(prev, p[idx] * m / (rank + 1))
        adj[idx] = prev
    return adj.tolist()


def cluster_bootstrap(stat: Callable[[np.ndarray], float], n: int, clusters: np.ndarray | None,
                      B: int, rng: np.random.Generator, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI of stat(index_array) resampling clusters (or rows if clusters is None)."""
    if clusters is None:
        groups = [np.array([i]) for i in range(n)]
    else:
        _, inv = np.unique(clusters, return_inverse=True)
        groups = [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[g] for g in pick])
        v = stat(idx)
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))
