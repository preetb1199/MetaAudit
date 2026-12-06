"""Lot certification: accept a data batch iff the upper confidence bound on its defect rate is <= tau.

Operating-characteristic (OC) curves: P(accept) as a function of the batch's true defect rate p.
Batches are built from real items (real human labels and real judge scores) with an exact defect
count, so the truth is known. A valid certificate has P(accept | p >= tau) <= alpha."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..estimators import make_strata, neyman_allocation, stratified_sample
from ..stats import wilson
from .audit_sim import _classical, _ppi_pp_smoothed, _stratified


def _wilson_upper(k, n, alpha):
    z = sps.norm.ppf(1 - alpha)
    p = k / n
    den = 1 + z * z / n
    return (p + z * z / (2 * n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den


def _skew(x):
    x = np.asarray(x, float)
    if len(x) < 3:
        return 0.0
    sd = float(x.std())
    return float(((x - x.mean()) ** 3).mean() / sd ** 3) if sd > 1e-12 else 0.0


def ec_upper(est: float, se: float, resid, z1: float, N: int | None = None) -> float:
    """One-sided upper bound with exact 1-term SRS-WOR Studentized Edgeworth skewness correction.

    Under SRS-WOR of size n from finite population N (sampling fraction f = n / N):
      UCB = est + se * (z1 + g * ((2 - f) * z1^2 + (1 - 2*f)) / (6 * sqrt(n) * sqrt(1 - f)))
    where g = sample skewness of the averaged residuals.
    When N is None (f -> 0), reduces identically to Hall (1992): z1 + g * (2*z1^2 + 1) / (6*sqrt(n)).
    """
    resid_arr = np.asarray(resid, float)
    n = len(resid_arr)
    if N is not None and N <= 0:
        raise ValueError("N must be positive")
    f = (n / float(N)) if N is not None else 0.0
    if se <= 0.0:
        return float(est)
    if (not np.isfinite(se)) or n < 3 or f >= 1.0 or (not np.isfinite(resid_arr).all()):
        return float(est + z1 * se)
    g = _skew(resid_arr)
    adj = g * ((2.0 - f) * z1 * z1 + (1.0 - 2.0 * f)) / (6.0 * np.sqrt(n) * np.sqrt(1.0 - f))
    return float(est + se * (z1 + adj))


def oc_curves(y, f, tau, batch_size, n_audit, p_grid, reps, alpha, n_strata, rng) -> pd.DataFrame:
    y = np.asarray(y, int)
    f = np.asarray(f, float)
    f = np.where(np.isfinite(f), f, np.nanmean(f))
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    z1 = float(sps.norm.ppf(1 - alpha))
    rows = []
    for p in p_grid:
        k = int(round(p * batch_size))
        if k > len(pos) or batch_size - k > len(neg):
            continue
        acc = {m: 0 for m in ["classical_wilson", "classical_clt", "classical_ec", "judge_only", "ppi_pp", "ppi_pp_ec",
                              "strat_ppi_pp"]}
        for _ in range(reps):
            b = np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, batch_size - k, replace=False)])
            yb, fb = y[b].astype(float), f[b]
            idx = rng.choice(batch_size, n_audit, replace=False)
            yl, fl = yb[idx], fb[idx]
            acc["classical_wilson"] += _wilson_upper(int(yl.sum()), n_audit, alpha) <= tau
            e, se = _classical(yl, batch_size)
            acc["classical_clt"] += e + z1 * se <= tau
            acc["classical_ec"] += ec_upper(e, se, yl, z1, N=batch_size) <= tau
            acc["judge_only"] += fb.mean() <= tau
            e, se, lam = _ppi_pp_smoothed(yl, fl, fb.sum(), (fb * fb).sum(), batch_size)
            acc["ppi_pp"] += e + z1 * se <= tau
            acc["ppi_pp_ec"] += ec_upper(e, se, yl - lam * fl, z1, N=batch_size) <= tau
            st = make_strata(fb, n_strata)
            H = int(st.max()) + 1
            tot = {h: ((st == h).sum(), fb[st == h].sum(), (fb[st == h] ** 2).sum()) for h in range(H)}
            sidx = stratified_sample(st, neyman_allocation(fb, st, n_audit), rng)
            e, se = _stratified(yb, fb, st, sidx, True, tot)
            # One-sided Student-t_{n - 2H} quantile for stratified estimator (honest finite-df bound)
            t1_s = float(sps.t.ppf(1 - alpha, max(n_audit - 2 * H, 1)))
            acc["strat_ppi_pp"] += e + t1_s * se <= tau
        for m, a in acc.items():
            rows.append({"p_true": k / batch_size, "method": m, "p_accept": a / reps, "reps": reps})
    return pd.DataFrame(rows)


def oc_summary(oc: pd.DataFrame, tau: float, power_at: float) -> pd.DataFrame:
    out = []
    for m, g in oc.groupby("method"):
        bad = g[g.p_true >= tau - 1e-9]
        good = g[np.isclose(g.p_true, power_at)] if np.isclose(g.p_true, power_at).any() else g[g.p_true <= power_at]
        worst = bad.loc[bad.p_accept.idxmax()] if len(bad) else None
        if worst is not None:
            lo, hi = wilson(int(round(worst.p_accept * worst.reps)), int(worst.reps), 0.05)
        else:
            lo, hi = np.nan, np.nan
        out.append({"method": m, "type1_max": float(bad.p_accept.max()) if len(bad) else np.nan,
                    "type1_max_lo": float(lo), "type1_max_hi": float(hi),
                    "power": float(good.p_accept.mean()) if len(good) else np.nan})
    return pd.DataFrame(out)
