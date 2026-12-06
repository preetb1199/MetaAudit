"""Repeated-audit simulation on a real finite population (true labels known for every item).

For each audit budget n and repetition, draw the audit sample, compute every estimator's CI,
and record coverage of the true population mean, width, and error. Uses running sums so a rep
costs O(n) instead of O(N).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..estimators import make_strata, neyman_allocation, ppi_pp_cluster, stratified_sample
from ..stats import wilson

ESTIMATORS = ["classical", "classical_wilson", "judge_only", "ppi", "ppi_pp", "ppi_pp_raw", "ppi_pp_superpop",
              "strat_classical", "strat_ppi_pp"]
NON_FPC_ESTIMATORS = {"classical_wilson", "ppi_pp_superpop"}
# ppi_pp          : finite-population PPI++ with Laplace-smoothed SE (proposed default for binary defects)
# ppi_pp_raw      : same point estimate, plain SE (ablation)
# ppi_pp_superpop : Angelopoulos et al. superpopulation variance (ablation, no extra Nu/N prefactor)
# xppi_cal        : cross-fitted power-tuned calibration of the primary judge score (needs X)
# xppi_ens        : cross-fitted power-tuned ensemble of all judges x protocols + length (needs X)
# active_ppi      : uncertainty-weighted Poisson sampling + Horvitz-Thompson rectifier


def t_crit(alpha: float, df: int) -> float:
    return float(sps.t.ppf(1 - alpha / 2, max(df, 1)))


def _var(s, ss, k):
    return max((ss - s * s / k) / (k - 1), 0.0) if k > 1 else np.nan


def _ppi_pp_fast(yl, fl, Sf, Sff, N, lam=None, design="finite"):
    """PPI++ given labelled arrays and population totals of f and f^2 (matches estimators.ppi_pp)."""
    yl = np.asarray(yl, float)
    fl = np.asarray(fl, float)
    n = len(yl)
    Nu = N - n
    if n < 2:
        return np.nan, np.inf, float(lam) if lam is not None else 0.0
    if design == "superpop" and Nu < 2:
        if lam == 0.0:
            return float(yl.mean()), float(np.sqrt(np.var(yl, ddof=1) / n)), 0.0
        return np.nan, np.inf, float(lam) if lam is not None else 0.0
    if lam is None:
        vf = float(np.var(fl, ddof=1))
        k = 1.0 if design == "finite" else (1.0 + n / Nu)
        lam = 0.0 if vf <= 1e-12 else float(np.cov(yl, fl, ddof=1)[0, 1] / (k * vf))
        lam = float(np.clip(lam, 0.0, 1.0))
    else:
        lam = float(lam)
    r = yl - lam * fl
    if design == "finite":
        est = float(lam * (Sf / N) + r.mean())
        se = float(np.sqrt(max(1.0 - n / N, 0.0) * np.var(r, ddof=1) / n))
    else:
        Su, Suu = Sf - fl.sum(), Sff - (fl * fl).sum()
        est = float(lam * (Su / Nu) + r.mean())
        var_sp = (lam ** 2) * _var(Su, Suu, Nu) / Nu + float(np.var(r, ddof=1)) / n
        se = float(np.sqrt(max(var_sp, 0.0)))
    return est, se, lam


def _ppi_pp_smoothed(yl, fl, Sf, Sff, N, design="finite", binary=True):
    """PPI++ with a Laplace-smoothed standard error for binary labels: the SE is the larger of the
    plain SE and the SE recomputed with one pseudo-defect and one pseudo-clean label at the mean judge
    score (same lambda; point estimate unchanged; unlabeled f_u invariant under superpop)."""
    e, se, lam = _ppi_pp_fast(yl, fl, Sf, Sff, N, design=design)
    if binary and np.isfinite(se):
        fb = Sf / N
        _, se2, _ = _ppi_pp_fast(np.r_[yl, 1.0, 0.0], np.r_[fl, fb, fb], Sf + 2 * fb, Sff + 2 * fb * fb, N + 2,
                                 lam=lam, design=design)
        se = max(se, se2)
    return e, se, lam


def _classical(yl, N):
    yl = np.asarray(yl, float)
    n = len(yl)
    return float(yl.mean()), float(np.sqrt(max(1.0 - n / N, 0.0) * np.var(yl, ddof=1) / n))


def _stratified(y, f, strata, idx, use_judge, tot):
    """Stratified estimator with per-stratum Laplace smoothing for binary labels."""
    N = len(y)
    est, var = 0.0, 0.0
    lab_strata = strata[idx]
    binary = set(np.unique(y)).issubset({0.0, 1.0})
    for h in range(strata.max() + 1):
        sel = idx[lab_strata == h]
        Nh, Sf, Sff = tot[h]
        yl, fl = y[sel], f[sel]
        if len(yl) < 2:
            return np.nan, np.inf
        if use_judge and Nh - len(yl) > 1:
            e, se, _ = _ppi_pp_smoothed(yl, fl, Sf, Sff, Nh, binary=binary)
        else:
            e, se = _classical(yl, Nh)
            if binary:
                se = max(se, _classical(np.r_[yl, 1.0, 0.0], Nh + 2)[1])
        w = Nh / N
        est += w * e
        var += w * w * se * se
    return est, np.sqrt(var)


def simulate(y: np.ndarray, f: np.ndarray, n_grid, reps: int, alpha: float, n_strata: int,
             rng: np.random.Generator, estimators=ESTIMATORS, X: np.ndarray | None = None,
             cluster_id: np.ndarray | None = None, cluster_sampled: bool = False) -> pd.DataFrame:
    """Repeated-audit simulation under item-level SRS-WOR (default) or cluster-level SRS-WOR.

    When cluster_sampled=True (requires cluster_id), each budget n in n_grid draws m = max(2, round(n / Mbar))
    whole clusters without replacement and evaluates cluster-aware Hajek PPI++ / classical / xppi.
    """
    from .advanced import active_ppi, inclusion_probs, xppi

    y = np.asarray(y, float)
    f = np.asarray(f, float)
    f = np.where(np.isfinite(f), f, np.nanmean(f))
    N = len(y)
    theta = float(y.mean())
    binary = set(np.unique(y)).issubset({0.0, 1.0})
    Sf, Sff = float(f.sum()), float((f * f).sum())
    f_mean = Sf / N
    strata = make_strata(f, n_strata)
    tot = {h: ((strata == h).sum(), f[strata == h].sum(), (f[strata == h] ** 2).sum()) for h in range(strata.max() + 1)}
    members = [np.flatnonzero(strata == h) for h in range(strata.max() + 1)]
    j_est = f_mean
    j_se = float(f.std(ddof=1) / np.sqrt(N))

    c_arr = np.asarray(cluster_id) if cluster_id is not None else None
    if cluster_sampled:
        if c_arr is None:
            raise ValueError("cluster_id is required when cluster_sampled=True")
        _, cinv = np.unique(c_arr, return_inverse=True)
        C = int(cinv.max()) + 1
        c_groups = [np.flatnonzero(cinv == g) for g in range(C)]
        mbar = N / C
    else:
        C, c_groups, mbar = N, None, 1.0

    rows = []
    for n in n_grid:
        n = int(min(n, N - 2))
        if cluster_sampled:
            m = int(np.clip(round(n / mbar), 2, max(C - 1, 2)))
            z = t_crit(alpha, m - 1)
            for rep in range(reps):
                sel_c = rng.choice(C, size=m, replace=False)
                idx = np.concatenate([c_groups[g] for g in sel_c])
                yl, fl, cl = y[idx], f[idx], c_arr[idx]
                res = {}
                if "classical" in estimators:
                    rc = ppi_pp_cluster(yl, fl, cl, f_mean, N, C, alpha=alpha, lam=0.0, binary=False)
                    res["classical"] = (rc["est"], rc["se"])
                if "judge_only" in estimators:
                    res["judge_only"] = (j_est, j_se)
                if "ppi" in estimators:
                    rp = ppi_pp_cluster(yl, fl, cl, f_mean, N, C, alpha=alpha, lam=1.0, binary=False)
                    res["ppi"] = (rp["est"], rp["se"])
                if "ppi_pp" in estimators:
                    rp = ppi_pp_cluster(yl, fl, cl, f_mean, N, C, alpha=alpha, lam=None, binary=binary)
                    res["ppi_pp"] = (rp["est"], rp["se"])
                if "ppi_pp_raw" in estimators:
                    rp = ppi_pp_cluster(yl, fl, cl, f_mean, N, C, alpha=alpha, lam=None, binary=False)
                    res["ppi_pp_raw"] = (rp["est"], rp["se"])
                if X is not None and "xppi_cal" in estimators:
                    res["xppi_cal"] = xppi(y, X[:, :1], idx, rng, binary=binary, cluster_id=c_arr,
                                           f_anchor=f, cluster_sampled=True)
                if X is not None and "xppi_ens" in estimators and X.shape[1] > 1:
                    res["xppi_ens"] = xppi(y, X, idx, rng, binary=binary, cluster_id=c_arr,
                                           f_anchor=f, cluster_sampled=True)
                for name, (e, se) in res.items():
                    lo, hi = e - z * se, e + z * se
                    rows.append((n, rep, name, e, lo, hi, float(lo <= theta <= hi), hi - lo, e - theta))
            continue

        alloc = neyman_allocation(f, strata, n)
        pi = inclusion_probs(f, n) if "active_ppi" in estimators else None
        z = t_crit(alpha, n - 1)                 # Student-t quantile for all CLT-based intervals
        zs = t_crit(alpha, n - 2 * len(alloc))   # stratified: df = n - 2H (conservative)
        for rep in range(reps):
            idx = rng.choice(N, size=n, replace=False)
            yl, fl = y[idx], f[idx]
            res = {}
            if "classical" in estimators:
                res["classical"] = _classical(yl, N)
            if "classical_wilson" in estimators:
                lo_w, hi_w = wilson(int(yl.sum()), n, alpha) if set(np.unique(yl)).issubset({0.0, 1.0}) else (np.nan, np.nan)
                res["classical_wilson"] = ((lo_w + hi_w) / 2, (hi_w - lo_w) / (2 * z))
            if "judge_only" in estimators:
                res["judge_only"] = (j_est, j_se)
            if "ppi" in estimators:
                e, se, _ = _ppi_pp_fast(yl, fl, Sf, Sff, N, lam=1.0)
                res["ppi"] = (e, se)
            if "ppi_pp" in estimators:
                e, se, _ = _ppi_pp_smoothed(yl, fl, Sf, Sff, N, binary=binary)
                res["ppi_pp"] = (e, se)
            if "ppi_pp_raw" in estimators:
                e, se, _ = _ppi_pp_fast(yl, fl, Sf, Sff, N)
                res["ppi_pp_raw"] = (e, se)
            if "ppi_pp_superpop" in estimators:
                e, se, _ = _ppi_pp_smoothed(yl, fl, Sf, Sff, N, design="superpop", binary=binary)
                res["ppi_pp_superpop"] = (e, se)
            if "strat_classical" in estimators or "strat_ppi_pp" in estimators:
                sidx = stratified_sample(strata, alloc, rng, members)
                if "strat_classical" in estimators:
                    res["strat_classical"] = _stratified(y, f, strata, sidx, False, tot)
                if "strat_ppi_pp" in estimators:
                    res["strat_ppi_pp"] = _stratified(y, f, strata, sidx, True, tot)
            if X is not None and "xppi_cal" in estimators:
                res["xppi_cal"] = xppi(y, X[:, :1], idx, rng, binary=binary, cluster_id=c_arr, f_anchor=f)
            if X is not None and "xppi_ens" in estimators and X.shape[1] > 1:
                res["xppi_ens"] = xppi(y, X, idx, rng, binary=binary, cluster_id=c_arr, f_anchor=f)
            if pi is not None:
                e, se, _ = active_ppi(y, f, pi, rng, binary=binary)
                res["active_ppi"] = (e, se)
            for name, (e, se) in res.items():
                q = zs if name.startswith("strat") else z
                lo, hi = e - q * se, e + q * se
                rows.append((n, rep, name, e, lo, hi, float(lo <= theta <= hi), hi - lo, e - theta))
    return pd.DataFrame(rows, columns=["n", "rep", "estimator", "est", "lo", "hi", "covered", "width", "err"]).assign(theta=theta)


def _boot_ess_ratios(wb: np.ndarray, we: np.ndarray, eb: np.ndarray, ee: np.ndarray,
                     rng: np.random.Generator, B: int) -> dict:
    ratio = float((wb.mean() / we.mean()) ** 2) if we.mean() > 0 else np.nan
    vb, ve = float(np.var(eb, ddof=1)), float(np.var(ee, ddof=1))
    emp = float(vb / ve) if ve > 1e-18 else np.nan
    b_nom, b_emp = [], []
    m = len(wb)
    for _ in range(B):
        i = rng.integers(0, m, m)
        wm = we[i].mean()
        b_nom.append((wb[i].mean() / wm) ** 2 if wm > 0 else np.nan)
        vei = float(np.var(ee[i], ddof=1))
        b_emp.append(float(np.var(eb[i], ddof=1)) / vei if vei > 1e-18 else np.nan)
    b_nom_a = np.asarray(b_nom, float)
    b_emp_a = np.asarray(b_emp, float)
    b_nom_f = b_nom_a[np.isfinite(b_nom_a)]
    b_emp_f = b_emp_a[np.isfinite(b_emp_a)]
    return {
        "ess_ratio": ratio,
        "ess_lo": float(np.quantile(b_nom_f, 0.025)) if len(b_nom_f) else np.nan,
        "ess_hi": float(np.quantile(b_nom_f, 0.975)) if len(b_nom_f) else np.nan,
        "audit_savings": float(1.0 - 1.0 / ratio) if (np.isfinite(ratio) and ratio > 0) else np.nan,
        "ess_emp": emp,
        "ess_emp_lo": float(np.quantile(b_emp_f, 0.025)) if len(b_emp_f) else np.nan,
        "ess_emp_hi": float(np.quantile(b_emp_f, 0.975)) if len(b_emp_f) else np.nan,
    }


def summarize(sim: pd.DataFrame, alpha: float, rng: np.random.Generator, B: int = 200,
              ess_reference: str | None = None) -> pd.DataFrame:
    """Summarize simulation coverage, width, bias, RMSE, and dual ESS metrics.

    Primary ESS reference defaults to FPC-matched `classical` when present (avoiding the ~3.4%
    no-FPC inflation of `classical_wilson`), while retaining `ess_vs_wilson` as an explicit
    legacy column whenever `classical_wilson` is also simulated.
    """
    out = []
    has_cl = bool((sim.estimator == "classical").any() and sim[sim.estimator == "classical"].width.notna().all())
    has_wil = bool((sim.estimator == "classical_wilson").any() and sim[sim.estimator == "classical_wilson"].width.notna().all())
    if ess_reference is not None:
        ref = ess_reference
    elif has_cl:
        ref = "classical"
    elif has_wil:
        ref = "classical_wilson"
    else:
        ref = "classical"
    base_df = sim[sim.estimator == ref].set_index(["n", "rep"])
    wil_df = sim[sim.estimator == "classical_wilson"].set_index(["n", "rep"]) if has_wil else None

    for (n, est), g in sim.groupby(["n", "estimator"]):
        k, m = int(g.covered.sum()), len(g)
        lo, hi = wilson(k, m, 0.05)
        row = {"n": n, "estimator": est, "coverage": k / m, "coverage_lo": lo, "coverage_hi": hi,
               "mean_width": float(g.width.mean()), "bias": float(g.err.mean()),
               "rmse": float(np.sqrt((g.err ** 2).mean())), "nominal": 1 - alpha, "ess_reference": ref}
        if est not in (ref, "judge_only") and len(base_df):
            b_n = base_df.loc[n]
            g_n = g.set_index("rep").reindex(b_n.index)
            row.update(_boot_ess_ratios(b_n["width"].values, g_n["width"].values,
                                        b_n["est"].values, g_n["est"].values, rng, B))
        if wil_df is not None and est not in ("classical_wilson", "judge_only"):
            w_n = wil_df.loc[n]
            g_n = g.set_index("rep").reindex(w_n.index)
            wb, we = w_n["width"].values, g_n["width"].values
            rw = float((wb.mean() / we.mean()) ** 2) if we.mean() > 0 else np.nan
            row["ess_vs_wilson"] = rw
        out.append(row)
    return pd.DataFrame(out)


def n_for_half_width(summary: pd.DataFrame, h: float, N: int | None = None) -> dict:
    """Human audits needed for CI half-width h using exact finite-population inversion.

    When N is provided, FPC estimators invert h = c_inf * sqrt((1 - n/N) / n), guaranteeing
    n_needed = N * n_inf / (N + n_inf) < N. Non-FPC estimators (`classical_wilson`, `ppi_pp_superpop`)
    invert h = c / sqrt(n). `judge_only` returns NaN because its width is independent of n.
    """
    res = {}
    for est, g in summary.groupby("estimator"):
        if est == "judge_only":
            res[est] = float("nan")
            continue
        if N is not None and est not in NON_FPC_ESTIMATORS:
            fpc = np.maximum(1.0 - g.n.values.astype(float) / float(N), 1e-12)
            c_inf = float(np.mean((g.mean_width.values / 2.0) * np.sqrt(g.n.values / fpc)))
            n_inf = (c_inf / h) ** 2
            res[est] = float((N * n_inf) / (N + n_inf))
        else:
            c = float(np.mean((g.mean_width.values / 2.0) * np.sqrt(g.n.values)))
            res[est] = float((c / h) ** 2)
    return res
