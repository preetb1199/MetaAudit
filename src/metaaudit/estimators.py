"""Mean / proportion estimators for auditing a finite population of N items.

Setting: every item i has a judge prediction f_i in [0,1] (e.g. P(defect)); a simple random
sample (or stratified or cluster sample) of n items receives a human label y_i. The target is the
finite-population mean  theta = (1/N) sum_i y_i  (e.g. the dataset defect rate), or the
superpopulation mean E[Y] when design="superpop".

All estimators return dict(est, se, lo, hi). Finite-population corrections are applied where
appropriate.
References:
  - Angelopoulos et al. (2023) "Prediction-powered inference" (Science)
  - Angelopoulos, Duchi & Zrnic (2023) "PPI++: Efficient Prediction-Powered Inference"
  - Sarndal, Swensson & Wretman (1992) "Model Assisted Survey Sampling" (Ch. 5-6)
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps

from .stats import z_crit


def _pack(est: float, se: float, alpha: float, df: int | None = None) -> dict:
    q = z_crit(alpha) if df is None else float(sps.t.ppf(1.0 - alpha / 2.0, max(int(df), 1)))
    return {"est": float(est), "se": float(se), "lo": float(est - q * se), "hi": float(est + q * se)}


def classical(y_lab: np.ndarray, N: int, alpha: float, df: int | None = None) -> dict:
    """Human-only SRS-WOR estimate with finite-population correction."""
    y_lab = np.asarray(y_lab, float)
    n = len(y_lab)
    fpc = max(1.0 - n / N, 0.0)
    se = float(np.sqrt(fpc * np.var(y_lab, ddof=1) / n)) if n > 1 else np.inf
    return _pack(float(np.mean(y_lab)) if n > 0 else np.nan, se, alpha, df=df)


def judge_only(f_all: np.ndarray, alpha: float) -> dict:
    """'Trust the judge': plug-in mean of predictions. Its CI ignores judge bias by construction."""
    f_all = np.asarray(f_all, float)
    N = len(f_all)
    se = float(np.std(f_all, ddof=1) / np.sqrt(N)) if N > 1 else np.inf
    return _pack(float(np.mean(f_all)) if N > 0 else np.nan, se, alpha)


def ppi_pp(y_lab: np.ndarray, f_lab: np.ndarray, f_unlab: np.ndarray, alpha: float,
           lam: float | None = None, design: str = "finite", df: int | None = None) -> dict:
    """PPI++ (power-tuned prediction-powered) mean estimator.

    design="finite" (default):
      Target is the finite-population mean theta_N = (1/N) sum_{i=1}^N y_i.
      Point estimate: theta_hat = lam * mean(f over ALL N items) + mean_lab(y - lam f).
      Var = (1 - n/N) * Var(y - lam f) / n  (Sarndal et al. 1992 difference estimator).
      Optimal lam = Cov(y, f) / Var(f), clipped to [0, 1].

    design="superpop":
      Target is the superpopulation expectation E_P[Y] under i.i.d. (S, U) with S perp U
      (Angelopoulos, Duchi & Zrnic 2023, PPI++).
      Point estimate: theta_hat = lam * mean(f_unlab) + mean_lab(y - lam f).
      Var = lam^2 * Var(f_unlab) / N_u + Var(y - lam f) / n  (no extra Nu/N prefactor).
      Optimal lam = Cov(y, f) / ((1 + n / N_u) * Var(f)), clipped to [0, 1].
    """
    y_lab = np.asarray(y_lab, float)
    f_lab = np.asarray(f_lab, float)
    f_unlab = np.asarray(f_unlab, float)
    n, Nu = len(y_lab), len(f_unlab)
    N = n + Nu
    if design not in ("finite", "superpop"):
        raise ValueError(f"Unknown design: {design!r}")
    if n < 2:
        out = _pack(np.nan, np.inf, alpha, df=df)
        out["lam"] = float(lam) if lam is not None else 0.0
        return out
    if design == "superpop" and Nu < 2:
        if lam == 0.0:
            est = float(np.mean(y_lab))
            se = float(np.sqrt(np.var(y_lab, ddof=1) / n))
            out = _pack(est, se, alpha, df=df)
            out["lam"] = 0.0
            return out
        out = _pack(np.nan, np.inf, alpha, df=df)
        out["lam"] = float(lam) if lam is not None else 0.0
        return out

    if lam is None:
        vf = float(np.var(f_lab, ddof=1))
        k = 1.0 if design == "finite" else (1.0 + n / Nu)
        lam = 0.0 if vf <= 1e-12 else float(np.cov(y_lab, f_lab, ddof=1)[0, 1] / (k * vf))
        lam = float(np.clip(lam, 0.0, 1.0))
    else:
        lam = float(lam)

    resid = y_lab - lam * f_lab
    if design == "finite":
        f_mean_all = (f_lab.sum() + f_unlab.sum()) / N
        est = float(lam * f_mean_all + resid.mean())
        se = float(np.sqrt(max(1.0 - n / N, 0.0) * np.var(resid, ddof=1) / n))
    else:
        est = float(lam * f_unlab.mean() + resid.mean())
        var_sp = (lam ** 2) * float(np.var(f_unlab, ddof=1)) / Nu + float(np.var(resid, ddof=1)) / n
        se = float(np.sqrt(max(var_sp, 0.0)))
    out = _pack(est, se, alpha, df=df)
    out["lam"] = lam
    return out


def ppi(y_lab, f_lab, f_unlab, alpha, design: str = "finite"):
    return ppi_pp(y_lab, f_lab, f_unlab, alpha, lam=1.0, design=design)


# ---------------------------------------------------------------- cluster SRS-WOR design
def ppi_pp_cluster(y_lab: np.ndarray, f_lab: np.ndarray, cluster_lab: np.ndarray,
                   f_mean_all: float, N: int, C: int, alpha: float = 0.1,
                   lam: float | None = None, method: str = "hajek", binary: bool = True) -> dict:
    """Cluster-sampled finite-population PPI++ estimator (SRS-WOR of m clusters out of C).

    Supports:
      method="hajek" (default): Taylor-linearized ratio-to-size cluster estimator (Sarndal et al.
        1992, Sec. 5.6 & 6.6). Eliminates cluster-size variance when cluster sizes M_c vary and
        reduces identically to HT when M_c is constant and to item SRS-WOR when M_c == 1.
      method="ht": Exact Horvitz-Thompson cluster-total difference estimator.
    """
    y_lab = np.asarray(y_lab, float)
    f_lab = np.asarray(f_lab, float)
    _, inv = np.unique(np.asarray(cluster_lab), return_inverse=True)
    m = int(inv.max()) + 1 if len(inv) else 0
    if m < 2:
        return {"est": float("nan"), "se": float("inf"), "lo": float("nan"), "hi": float("nan"),
                "lam": 0.0, "df": 0, "m": m, "n": int(len(y_lab))}

    mc = np.bincount(inv).astype(float)
    tyc = np.bincount(inv, weights=y_lab)
    tfc = np.bincount(inv, weights=f_lab)
    n_s = float(mc.sum())
    fpc = max(1.0 - m / C, 0.0)

    if method == "ht":
        mbar = N / C
        if lam is None:
            vf = float(np.var(tfc, ddof=1))
            lam = 0.0 if vf <= 1e-12 else float(np.clip(np.cov(tyc, tfc, ddof=1)[0, 1] / vf, 0.0, 1.0))
        else:
            lam = float(lam)
        trc = tyc - lam * tfc
        est = float(lam * f_mean_all + trc.mean() / mbar)
        var = float(fpc * np.var(trc, ddof=1) / (m * mbar * mbar))
        if binary:
            tr2 = np.r_[trc, mbar * (1.0 - lam * f_mean_all), mbar * (0.0 - lam * f_mean_all)]
            var = max(var, float(max(1.0 - (m + 2) / (C + 2), 0.0) * np.var(tr2, ddof=1) / ((m + 2) * mbar * mbar)))
    elif method == "hajek":
        ybar_s, fbar_s = float(tyc.sum() / n_s), float(tfc.sum() / n_s)
        ty_t = tyc - mc * ybar_s
        tf_t = tfc - mc * fbar_s
        if lam is None:
            den = float(np.dot(tf_t, tf_t))
            lam = 0.0 if den <= 1e-12 else float(np.clip(np.dot(ty_t, tf_t) / den, 0.0, 1.0))
        else:
            lam = float(lam)
        tr_t = ty_t - lam * tf_t
        est = float(lam * f_mean_all + (ybar_s - lam * fbar_s))
        var = float(fpc * m * np.dot(tr_t, tr_t) / (n_s * n_s * (m - 1)))
        if binary:
            mbar_s = n_s / m
            mc2 = np.r_[mc, mbar_s, mbar_s]
            ty2 = np.r_[tyc, mbar_s * 1.0, 0.0]
            tf2 = np.r_[tfc, mbar_s * f_mean_all, mbar_s * f_mean_all]
            n2 = float(mc2.sum())
            tr2 = (ty2 - mc2 * (ty2.sum() / n2)) - lam * (tf2 - mc2 * (tf2.sum() / n2))
            var = max(var, float(max(1.0 - (m + 2) / (C + 2), 0.0) * (m + 2) * np.dot(tr2, tr2) / (n2 * n2 * (m + 1))))
    else:
        raise ValueError(f"Unknown cluster method: {method!r}")

    se = float(np.sqrt(max(var, 0.0)))
    out = _pack(est, se, alpha, df=m - 1)
    out.update({"lam": lam, "df": m - 1, "m": m, "n": int(n_s)})
    return out


# ---------------------------------------------------------------- stratified designs
def make_strata(f_all: np.ndarray, n_strata: int) -> np.ndarray:
    """Strata from judge-score quantiles (label-free design)."""
    if n_strata <= 1:
        return np.zeros(len(f_all), dtype=int)
    qs = np.quantile(f_all, np.linspace(0, 1, n_strata + 1)[1:-1])
    s = np.searchsorted(np.unique(qs), f_all, side="right")
    _, s = np.unique(s, return_inverse=True)
    return s


def neyman_allocation(f_all: np.ndarray, strata: np.ndarray, n: int, min_per: int = 8,
                      mix: float = 0.5) -> np.ndarray:
    """Allocate n labels across strata with weights mix*Neyman + (1-mix)*proportional."""
    H = strata.max() + 1
    Nh = np.bincount(strata, minlength=H).astype(float)
    pbar = np.array([f_all[strata == h].mean() for h in range(H)])
    sig = np.sqrt(np.clip(pbar * (1 - pbar), 1e-4, None))
    w = mix * (Nh * sig) / (Nh * sig).sum() + (1 - mix) * Nh / Nh.sum()
    alloc = np.maximum(min_per, np.floor(n * w / w.sum())).astype(int)
    alloc = np.minimum(alloc, Nh.astype(int))
    while alloc.sum() > n and (alloc > min_per).any():
        alloc[np.argmax(np.where(alloc > min_per, alloc, -1))] -= 1
    i = 0
    while alloc.sum() < n and (alloc < Nh).any():
        h = int(np.argsort(-(w / np.maximum(alloc, 1)))[i % H])
        if alloc[h] < Nh[h]:
            alloc[h] += 1
        i += 1
    return alloc


def stratified_sample(strata: np.ndarray, alloc: np.ndarray, rng: np.random.Generator,
                      members: list[np.ndarray] | None = None) -> np.ndarray:
    """Stratified SRS without replacement. Pass precomputed `members` to avoid O(N) work per call."""
    members = members or [np.flatnonzero(strata == h) for h in range(len(alloc))]
    return np.concatenate([m[rng.permutation(len(m))[: int(k)]] if k > len(m) // 4 else
                           rng.choice(m, size=int(k), replace=False) for m, k in zip(members, alloc)])


def stratified(y: np.ndarray, f: np.ndarray, strata: np.ndarray, lab_idx: np.ndarray, alpha: float,
               use_judge: bool) -> dict:
    """Stratified estimator; within stratum either human-only (use_judge=False) or PPI++."""
    N = len(f)
    lab = np.zeros(N, dtype=bool)
    lab[lab_idx] = True
    est, var = 0.0, 0.0
    for h in range(strata.max() + 1):
        m = strata == h
        Wh = m.sum() / N
        yl, fl, fu = y[m & lab], f[m & lab], f[m & ~lab]
        if use_judge and len(fu) > 1:
            r = ppi_pp(yl, fl, fu, alpha)
        else:
            r = classical(yl, int(m.sum()), alpha)
        if not np.isfinite(r["se"]):
            return _pack(np.nan, np.inf, alpha)
        est += Wh * r["est"]
        var += Wh ** 2 * r["se"] ** 2
    return _pack(est, np.sqrt(var), alpha)
