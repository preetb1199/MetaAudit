"""Verification asymmetry and the 'twice the data' bound (Dorner, Nastl & Hardt, ICLR 2025).

Per (domain, generator, judge) cell, in Dorner's notation with s = 1 - y (1 = generator correct):
  b       generator accuracy
  AG      judge agreement (binary verdict: defect iff score <= threshold)
  SO      soft agreement of the cross-fitted, cluster-grouped isotonic-recalibrated proxy R(f)
  eps     judge-to-generator error ratio: (1 - AG)/(1 - b)  [binary]   (1 - SO)/(1 - b)  [soft]
  bound   tau <= 2/eps (Theorems 15-16 with explicit domain guards: 0 < eps_b <= 1 for binary,
          0 < eps_s <= 2*b for calibrated soft; plus strict Theorem 15 bound_soft_thm15 for eps_s < 1)
  tau     best possible sample-efficiency factor 1/(1 - rho^2) (Thm 5), binary and soft,
          and the REALISED PPI++ variance ratio from repeated-audit simulation.
Plus balanced-agreement bounds (Thm 12), self-audit flags, and cluster bootstrap CIs by problem."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.isotonic import IsotonicRegression

from .audit_sim import simulate, summarize


def _rho2(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1] ** 2)


def recalibrate(y, f, rng, folds=2, clusters=None):
    """Cross-fitted isotonic recalibration R(f) = P(y=1 | f).

    When `clusters` is provided, all observations sharing the same cluster ID (including duplicate
    copies created inside cluster bootstrap draws) are placed in the SAME fold, eliminating
    train/test leakage across folds.
    """
    y, f = np.asarray(y, float), np.asarray(f, float)
    n = len(y)
    if clusters is None:
        out = np.empty(n)
        perm = rng.permutation(n)
        parts = np.array_split(perm, folds)
        for k in range(folds):
            te = parts[k]
            tr = np.concatenate([parts[j] for j in range(folds) if j != k])
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(f[tr], y[tr])
            out[te] = iso.predict(f[te])
        return out
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    n_g = int(inv.max()) + 1
    if n_g < 2:
        return np.full(n, float(np.mean(y)))
    k_eff = min(int(folds), n_g)
    g_parts = np.array_split(rng.permutation(n_g), k_eff)
    out = np.empty(n)
    for part in g_parts:
        te = np.isin(inv, part)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(f[~te], y[~te])
        out[te] = iso.predict(f[te])
    return out


def cell_stats(y, f, flag, rng, clusters=None) -> dict:
    y = np.asarray(y, float)
    f = np.where(np.isfinite(f), f, np.nanmean(f))
    flag = np.asarray(flag, float)
    b = float(1.0 - y.mean())
    AG = float((flag == y).mean())
    R = recalibrate(y, f, rng, clusters=clusters)
    SO = float((y * R + (1.0 - y) * (1.0 - R)).mean())
    tpr_s = float(((flag == 0) & (y == 0)).sum() / max((y == 0).sum(), 1))   # P(judge says ok | ok)
    tnr_s = float(((flag == 1) & (y == 1)).sum() / max((y == 1).sum(), 1))   # P(judge flags | defect)
    BA = (tpr_s + tnr_s) / 2.0
    r2b, r2s = _rho2(y, flag), _rho2(y, R)
    err_g = max(1.0 - b, 1e-9)
    eps_b, eps_s = (1.0 - AG) / err_g, (1.0 - SO) / err_g
    lo_ba = 4.0 * b * (1.0 - b) * (2.0 * BA - 1.0) ** 2

    # Exact Dorner et al. (ICLR 2025) Theorems 15-16 domain guards
    if 0.5 <= b < 1.0 and AG == 1.0:
        bound_binary = np.inf
    elif 0.5 <= b < 1.0 and AG >= 0.5 and 0.0 < eps_b <= 1.0:
        bound_binary = 2.0 / eps_b
    else:
        bound_binary = np.nan

    if b < 1.0 and eps_s == 0.0:
        bound_soft = np.inf
        bound_soft_thm15 = np.inf
    else:
        bound_soft = (2.0 / eps_s) if (b < 1.0 and 0.0 < eps_s <= 2.0 * b) else np.nan
        bound_soft_thm15 = (2.0 / eps_s) if (b < 1.0 and 0.0 < eps_s < 1.0) else np.nan

    return {"b": b, "defect_rate": 1.0 - b, "AG": AG, "SO": SO, "BA": BA, "judge_recall": tnr_s,
            "rho2_binary": r2b, "rho2_soft": r2s,
            "tau_binary": 1.0 / (1.0 - min(r2b, .999)), "tau_soft": 1.0 / (1.0 - min(r2s, .999)),
            "eps_binary": eps_b, "eps_soft": eps_s,
            "bound_binary": bound_binary,
            "bound_soft": bound_soft,
            "bound_soft_thm15": bound_soft_thm15,
            "tau_ba_lower": 1.0 / (1.0 - min(lo_ba, .999)), "tau_ba_upper": 1.0 / (1.0 - min(abs(2 * BA - 1), .999))}


def bootstrap_cell(y, f, flag, clusters, B, rng) -> dict:
    clusters_arr = np.asarray(clusters)
    _, inv = np.unique(clusters_arr, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
    keys = ["tau_soft", "eps_soft", "tau_binary", "eps_binary", "AG"]
    vals = {k: [] for k in keys}
    for _ in range(B):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        if y[idx].std() == 0:
            continue
        # Pass ORIGINAL cluster IDs so duplicate copies of a resampled cluster stay in the SAME fold
        s = cell_stats(y[idx], f[idx], flag[idx], rng, clusters=clusters_arr[idx])
        for k in keys:
            vals[k].append(s[k])
    return {f"{k}_{q}": float(np.quantile(v, p)) for k, v in vals.items() if v for q, p in (("lo", .025), ("hi", .975))}


def family(model: str) -> str:
    m = model.lower()
    for k in ("gpt", "deepseek", "qwen", "llama", "claude", "gemini", "mock"):
        if k in m:
            return k
    return m.split("/")[0]


def dorner_table(v: pd.DataFrame, jd: pd.DataFrame, cfg: dict, rng, B: int = 300, sim_reps: int = 300,
                 protocol: str = "verify") -> pd.DataFrame:
    thr = int(cfg["data"]["defect_threshold"])
    specs = {s["name"]: s for s in cfg["judges"]}
    gens = {g["name"]: g for g in (cfg["verifiable"].get("generators") or [cfg["verifiable"]["generator"]])}
    s = jd[(jd.kind == "score") & (jd.protocol == protocol) & (~jd.spotlight.astype(bool)) & (jd.variant == "orig")]
    s = s[["judge", "item_id", "p_defect", "score"]]
    d = v[["item_id", "problem_id", "domain", "generator", "y"]].merge(s, on="item_id")
    rows = []
    for (dom, gen, j), g in d.groupby(["domain", "generator", "judge"]):
        if len(g) < 100 or g.y.nunique() < 2:
            continue
        y = g.y.values.astype(float)
        f = g.p_defect.values.astype(float)
        sc = g.score.values.astype(float)
        flag = np.where(np.isfinite(sc), (sc <= thr).astype(float), (np.nan_to_num(f, nan=0.5) >= .5).astype(float))
        cids = g.problem_id.values
        st = cell_stats(y, f, flag, rng, clusters=cids)
        st.update(bootstrap_cell(y, np.where(np.isfinite(f), f, np.nanmean(f)), flag, cids, B, rng))
        n = int(min(400, len(g) // 4))
        sim = simulate(y, f, [n], sim_reps, cfg["audit"]["alpha"], 1, rng, estimators=["classical", "ppi_pp"])
        sm = summarize(sim, cfg["audit"]["alpha"], rng, B=100, ess_reference="classical").set_index("estimator").loc["ppi_pp"]
        js, gs = specs.get(j, {}), gens.get(gen, {})
        jm, gm = js.get("model", j), gs.get("model", gen)
        jr, gr = bool(js.get("reasoning", False)), bool(gs.get("reasoning", False))
        rows.append({"domain": dom, "generator": gen, "judge": j, "N": len(g), "parse_rate": float(np.isfinite(sc).mean()),
                     "judge_reasoning": jr, "self_audit": (jm == gm and jr == gr), "same_family": family(jm) == family(gm),
                     "tau_observed_ppi": float(sm.ess_ratio), "tau_observed_emp": float(sm.ess_emp),
                     "tau_observed_lo": float(sm.ess_lo), "tau_observed_hi": float(sm.ess_hi),
                     "coverage_ppi": float(sm.coverage), "n_audit": n, **st})
    t = pd.DataFrame(rows)
    if len(t):
        t["beats_two"] = t.tau_soft_lo > 2 if "tau_soft_lo" in t else False
        t["violates_bound"] = (t.bound_soft.notna() & (t.tau_soft_lo > t.bound_soft)) if "tau_soft_lo" in t else False
    return t


def asymmetry_table(t: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """For models that are both a generator and a judge: verifying accuracy (AG on every generator's
    outputs, and on its own) vs generating accuracy b on the same domain."""
    if not len(t) or "judge" not in t.columns:
        return pd.DataFrame()
    specs = {s["name"]: s for s in cfg["judges"]}
    gens = cfg["verifiable"].get("generators") or [cfg["verifiable"]["generator"]]
    out = []
    for g in gens:
        twins = [n for n, s in specs.items() if s.get("model") == g["model"]
                 and bool(s.get("reasoning", False)) == bool(g.get("reasoning", False))]
        for j in twins:
            for dom, h in t[t.judge == j].groupby("domain"):
                own = h[h.generator == g["name"]]
                if own.empty:
                    continue
                out.append({"model": g["model"], "domain": dom, "generation_accuracy": float(own.b.iloc[0]),
                            "verify_agreement_own": float(own.AG.iloc[0]), "verify_agreement_all": float(h.AG.mean()),
                            "asymmetry_own": float(own.AG.iloc[0] - own.b.iloc[0]),
                            "eps_own": float(own.eps_soft.iloc[0]), "tau_own": float(own.tau_soft.iloc[0])})
    return pd.DataFrame(out)


def _cluster_vcov(A: np.ndarray, r: np.ndarray, bread: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    n, k = A.shape
    uniq = np.unique(clusters)
    G = len(uniq)
    if G < 2:
        return np.zeros((k, k))
    meat = np.zeros((k, k))
    for u in uniq:
        idx = clusters == u
        s = A[idx].T @ r[idx]
        meat += np.outer(s, s)
    dof = (G / (G - 1)) * ((n - 1) / max(n - k, 1))
    return dof * (bread @ meat @ bread)


def regression(t: pd.DataFrame) -> pd.DataFrame:
    """OLS of log(tau_soft) on log(1/eps_soft) + domain + reasoning + self-audit.

    Reports HC1 SEs alongside two-way CGM clustered SEs (`judge` x `domain__generator`) and
    Student-t p-values (`df = n - k`) to account for cross-classified cell dependence.
    Note: because tau_soft ~= 2*b/eps_soft for calibrated R(f), log(1/eps_soft) is strongly
    algebraically coupled with log(tau_soft); interpret residual terms accordingly.
    """
    if not len(t) or "eps_soft" not in t.columns:
        return pd.DataFrame()
    d = t[np.isfinite(t.eps_soft) & (t.eps_soft > 0)].copy()
    if len(d) < 8:
        return pd.DataFrame()
    X = pd.DataFrame({"const": 1.0, "log_inv_eps": np.log(1 / d.eps_soft.values),
                      "reasoning": d.judge_reasoning.astype(float).values, "self_audit": d.self_audit.astype(float).values})
    for dom in sorted(d.domain.unique())[1:]:
        X[f"domain_{dom}"] = (d.domain.values == dom).astype(float)
    X = X.loc[:, X.std() > 0].assign(const=1.0) if (X.drop(columns="const").std() > 0).any() else X
    yv = np.log(d.tau_soft.values)
    A = X.values
    beta, *_ = np.linalg.lstsq(A, yv, rcond=None)
    r = yv - A @ beta
    n, k = A.shape
    df_t = max(n - k, 1)
    bread = np.linalg.pinv(A.T @ A)
    meat = A.T @ (A * (r ** 2)[:, None])
    se = np.sqrt(np.maximum(np.diag(bread @ meat @ bread) * n / df_t, 0.0))
    # Two-way Cameron-Gelbach-Miller (judge x domain__generator) SEs when cluster labels exist
    if "judge" in d.columns and "generator" in d.columns and "domain" in d.columns:
        g1 = d["judge"].astype(str).values
        g2 = (d["domain"].astype(str) + "__" + d["generator"].astype(str)).values
        g12 = np.array([f"{a}__{b}" for a, b in zip(g1, g2)])
        v_tw = _cluster_vcov(A, r, bread, g1) + _cluster_vcov(A, r, bread, g2) - _cluster_vcov(A, r, bread, g12)
        se_tw = np.sqrt(np.maximum(np.diag(v_tw), np.diag(bread @ meat @ bread) * n / df_t))
    else:
        se_tw = se
    p_t = np.array([float(2.0 * (1.0 - sps.t.cdf(abs(b_i) / max(s_i, 1e-12), df=df_t))) for b_i, s_i in zip(beta, se)])
    r2 = 1 - (r ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
    return pd.DataFrame({
        "term": X.columns, "coef": beta, "se_hc1": se, "se_twoway": se_tw,
        "p_t_hc1": p_t, "df_t": df_t, "n_cells": n, "r2": r2,
    })


def breakeven_table(v: pd.DataFrame, jd: pd.DataFrame, t: pd.DataFrame, half_width: float = 0.02,
                    alpha: float = 0.05) -> pd.DataFrame:
    """Human label price above which paying for the judge saves money, using exact finite-population
    FPC sample-size formulas and matching both verifiable (`verify`) and subjective (`rubric`) costs."""
    if t.empty:
        return t
    cost_col = "unit_cost" if "unit_cost" in jd.columns else "cost"
    cost_parts = []
    if v is not None and len(v):
        cv = jd[(jd.kind == "score") & (jd.protocol == "verify")].merge(v[["item_id", "domain"]], on="item_id")
        if len(cv):
            cost_parts.append(cv.groupby(["judge", "domain"])[cost_col].mean().rename("judge_usd_per_item").reset_index())
    cs = jd[(jd.kind == "score") & (jd.protocol == "rubric") & (~jd.spotlight.astype(bool)) & (jd.variant == "orig")]
    if len(cs):
        sub_c = cs.groupby("judge")[cost_col].mean().rename("judge_usd_per_item").reset_index()
        sub_c["domain"] = "subjective"
        cost_parts.append(sub_c[["judge", "domain", "judge_usd_per_item"]])
    cpi = pd.concat(cost_parts, ignore_index=True) if cost_parts else pd.DataFrame(columns=["judge", "domain", "judge_usd_per_item"])
    d = t.merge(cpi, on=["judge", "domain"], how="left")

    z = float(sps.norm.ppf(1.0 - alpha / 2.0))
    p = d.defect_rate.values.astype(float)
    N = d.N.values.astype(float)
    tau = d.tau_observed_ppi.values.astype(float)
    n_inf = (z ** 2) * p * (1.0 - p) / (half_width ** 2)
    n_cl_fpc = (N * n_inf) / (N + n_inf)
    tau_eff = np.maximum(tau, 1.0)
    n_ppi_fpc = (N * n_inf) / (tau_eff * N + n_inf)
    saved = n_cl_fpc - n_ppi_fpc
    judge_tot = d.judge_usd_per_item.fillna(0.0).values * N
    be = np.where(
        tau > 1.0,
        judge_tot / np.maximum(saved, 1e-12),
        np.where(judge_tot > 0.0, np.inf, np.nan),
    )
    d["n_human_classical"] = n_cl_fpc
    d["n_human_with_judge"] = n_ppi_fpc
    d["judge_usd_total"] = judge_tot
    d["breakeven_human_usd_per_label"] = be
    return d[["domain", "generator", "judge", "N", "tau_observed_ppi", "n_human_classical", "n_human_with_judge",
              "judge_usd_total", "breakeven_human_usd_per_label"]]
