"""The audit-savings law, pilot uncertainty quantification, and label-reliability ceiling.

(1) Law: the effective human-audit multiplier of PPI++ is ~1/(1-rho^2), rho = corr(label, judge score)
    (established by Dorner, Nastl & Hardt, ICLR 2025, Prop. 4 & Thm. 5).
    Practitioners estimate rho from a small pilot audit; we provide distribution-free
    influence-function Sandwich Fisher-z and BCa bootstrap confidence intervals for M = 1/(1-rho^2).
(2) Ceiling: with noisy human labels, rho <= sqrt(reliability of the label) (classical attenuation),
    estimated with item-equal-weighted ICC and harmonic-mean Spearman-Brown (eliminating k_i(k_i-1)
    pair-weighting bias on adaptive HelpSteer2 items) plus legacy and unconditional-prefix sensitivities.
(3) Verifiable validation: reports BOTH parsed-only and unconditional end-to-end metrics with exact
    Manski [worst, best] partial-identification bounds for MNAR parse failures.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

from .audit_sim import simulate, summarize
from .validation import ece


def predicted_ess(rho: float) -> float:
    r2 = min(rho * rho, 0.999)
    return 1.0 / (1.0 - r2)


def pilot_ess_ci(y_p: np.ndarray, f_p: np.ndarray, alpha: float = 0.10, N: int | None = None,
                 cluster_id: np.ndarray | None = None, B: int = 0,
                 rng: np.random.Generator | None = None) -> dict:
    """Distribution-free Influence-Function Sandwich Fisher-z CI (and optional BCa bootstrap CI)
    for the audit-savings multiplier M = 1 / (1 - rho^2) from a pilot sample."""
    y_p, f_p = np.asarray(y_p, float), np.asarray(f_p, float)
    n = len(y_p)
    if n < 5 or y_p.std(ddof=1) <= 1e-12 or f_p.std(ddof=1) <= 1e-12:
        return {"rho": 0.0, "M_hat": 1.0, "M_bc": 1.0, "M_lo": 1.0, "M_hi": 1.0,
                "M_lo_bn": 1.0, "M_hi_bn": 1.0, "se_z_if": np.nan, "se_z_bn": np.nan, "df": max(n - 3, 1)}
    r = float(np.corrcoef(y_p, f_p)[0, 1])
    M_hat = predicted_ess(max(r, 0.0))
    yt = (y_p - y_p.mean()) / y_p.std(ddof=1)
    ft = (f_p - f_p.mean()) / f_p.std(ddof=1)
    psi = yt * ft - 0.5 * r * (yt * yt + ft * ft)
    fpc = max(1.0 - n / float(N), 0.0) if N is not None else 1.0
    df = max(n - 3, 1)
    if cluster_id is not None:
        _, inv = np.unique(np.asarray(cluster_id), return_inverse=True)
        m = int(inv.max()) + 1
        if m >= 4:
            psi_c = np.bincount(inv, weights=psi)
            var_r = (m / (n * n * (m - 1))) * float(np.sum((psi_c - psi_c.mean()) ** 2)) * fpc
            df = m - 3
        else:
            var_r = fpc * float(np.var(psi, ddof=1)) / n
    else:
        var_r = fpc * float(np.var(psi, ddof=1)) / n
    se_z_bn = float(np.sqrt(max(fpc, 0.0) / df))
    se_z_if = max(float(np.sqrt(max(var_r, 0.0))) / max(1.0 - r * r, 1e-6), se_z_bn)
    q = float(sps.t.ppf(1.0 - alpha / 2.0, df))
    z0 = float(np.arctanh(np.clip(r, -0.9999, 0.9999)))
    r_lo = max(0.0, float(np.tanh(z0 - q * se_z_if)))
    r_hi = max(0.0, float(np.tanh(z0 + q * se_z_if)))
    r_lo_bn = max(0.0, float(np.tanh(z0 - q * se_z_bn)))
    r_hi_bn = max(0.0, float(np.tanh(z0 + q * se_z_bn)))
    M_bc = max(1.0, float(M_hat - (2.0 * M_hat - 1.0) * (se_z_if ** 2)))
    out = {
        "rho": r, "M_hat": M_hat, "M_bc": M_bc,
        "M_lo": predicted_ess(r_lo), "M_hi": predicted_ess(r_hi),
        "M_lo_bn": predicted_ess(r_lo_bn), "M_hi_bn": predicted_ess(r_hi_bn),
        "se_z_if": se_z_if, "se_z_bn": se_z_bn, "df": df,
    }
    if rng is not None and B > 0:
        if cluster_id is not None:
            _, inv = np.unique(np.asarray(cluster_id), return_inverse=True)
            grps = [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
            rb_list = []
            for _ in range(B):
                idx_b = np.concatenate([grps[g] for g in rng.integers(0, len(grps), len(grps))])
                yb, fb = y_p[idx_b], f_p[idx_b]
                rb_list.append(0.0 if yb.std() == 0 or fb.std() == 0 else float(np.corrcoef(yb, fb)[0, 1]))
            rb = np.asarray(rb_list)
        else:
            bi = rng.integers(0, n, (B, n))
            yb, fb = y_p[bi], f_p[bi]
            yc, fc = yb - yb.mean(1, keepdims=True), fb - fb.mean(1, keepdims=True)
            den = np.sqrt((yc * yc).sum(1) * (fc * fc).sum(1))
            rb = np.where(den > 1e-12, (yc * fc).sum(1) / np.maximum(den, 1e-12), 0.0)
        z_b = float(sps.norm.ppf(np.clip(np.mean(rb < r), 1.0 / (B + 1), B / (B + 1))))
        psi_acc = psi_c if (cluster_id is not None and m >= 4) else psi
        a_den = float(np.sum(psi_acc * psi_acc)) ** 1.5
        acc = float(np.sum(psi_acc ** 3)) / (6.0 * a_den) if a_den > 1e-12 else 0.0
        z_lo, z_hi = float(sps.norm.ppf(alpha / 2.0)), float(sps.norm.ppf(1.0 - alpha / 2.0))
        a1 = float(sps.norm.cdf(z_b + (z_b + z_lo) / max(1.0 - acc * (z_b + z_lo), 1e-4)))
        a2 = float(sps.norm.cdf(z_b + (z_b + z_hi) / max(1.0 - acc * (z_b + z_hi), 1e-4)))
        out["M_lo_bca"] = predicted_ess(max(0.0, float(np.quantile(rb, np.clip(a1, 0.0, 1.0)))))
        out["M_hi_bca"] = predicted_ess(max(0.0, float(np.quantile(rb, np.clip(a2, 0.0, 1.0)))))
    return out


def pilot_prediction(y, f, n_pilot, draws, rng) -> np.ndarray:
    N = len(y)
    out = []
    for _ in range(draws):
        i = rng.choice(N, n_pilot, replace=False)
        if y[i].std() == 0 or f[i].std() == 0:
            out.append(1.0)
            continue
        r = np.corrcoef(y[i], f[i])[0, 1]
        out.append(predicted_ess(max(r, 0.0)))
    return np.array(out)


def law_table(combos, cfg, rng) -> pd.DataFrame:
    """combos: list of dicts with keys domain, judge, protocol, target, y, f."""
    v = cfg["verifiable"]
    a = cfg["audit"]
    rows = []
    for c in combos:
        y, f = np.asarray(c["y"], float), np.asarray(c["f"], float)
        f = np.where(np.isfinite(f), f, np.nanmean(f))
        if y.std() == 0 or f.std() == 0:
            continue
        n = int(min(v["law_n"], len(y) // 4))
        sim = simulate(y, f, [n], v["law_reps"], a["alpha"], 1, rng, estimators=["classical", "ppi_pp"])
        s = summarize(sim, a["alpha"], rng, B=100, ess_reference="classical").set_index("estimator").loc["ppi_pp"]
        rho = float(np.corrcoef(y, f)[0, 1])
        m_full = predicted_ess(rho)
        pp_vals, ci_cov = [], []
        n_pil = int(min(v["n_pilot"], len(y) - 1))
        for _ in range(int(v["pilot_draws"])):
            i = rng.choice(len(y), n_pil, replace=False)
            ci = pilot_ess_ci(y[i], f[i], alpha=a["alpha"], N=len(y))
            pp_vals.append(ci["M_hat"])
            ci_cov.append(float(ci["M_lo"] <= m_full <= ci["M_hi"]))
        pp = np.asarray(pp_vals)
        obs = float(s.ess_ratio)
        rows.append({"domain": c["domain"], "judge": c["judge"], "protocol": c["protocol"], "target": c["target"],
                     "N": len(y), "prevalence": float(y.mean()), "rho": rho, "ess_predicted_full_rho": m_full,
                     "ess_observed": obs, "ess_observed_lo": float(s.ess_lo), "ess_observed_hi": float(s.ess_hi),
                     "ess_observed_emp": float(s.ess_emp),
                     "coverage": float(s.coverage), "n": n, "pilot_pred_median": float(np.median(pp)),
                     "pilot_pred_p10": float(np.quantile(pp, 0.1)), "pilot_pred_p90": float(np.quantile(pp, 0.9)),
                     "pilot_abs_rel_err_median": float(np.median(np.abs(pp - obs) / obs)),
                     "pilot_within_10pct": float(np.mean(np.abs(pp - obs) / obs <= 0.10)),
                     "pilot_ci_coverage_if": float(np.mean(ci_cov)),
                     "full_rho_abs_rel_err": abs(m_full - obs) / obs})
    return pd.DataFrame(rows)


def reliability_ceiling(dis: pd.DataFrame | None, attribute: str, threshold: int) -> dict:
    """Item-equal-weighted single-annotator ICC r1 and consensus reliability (harmonic-mean
    Spearman-Brown + direct variance reliability), eliminating k_i(k_i-1) pair-weighting bias
    on adaptive HelpSteer2 items while preserving legacy pair-weighted and unconditional-prefix metrics."""
    if dis is None or len(dis) == 0:
        return {"available": False}
    d = dis[dis.attribute == attribute]
    if "annotator" in d.columns:
        groups = [g.sort_values("annotator").rating.values.astype(float) for _, g in d.groupby("item_key") if len(g) >= 2]
    else:
        groups = [g.rating.values.astype(float) for _, g in d.groupby("item_key") if len(g) >= 2]
    if len(groups) < 20:
        return {"available": False}
    ks = np.array([len(r) for r in groups], float)
    k_mean = float(ks.mean())
    k_harm = float(1.0 / np.mean(1.0 / ks))
    out = {
        "available": True, "n_items": int(len(groups)),
        "mean_annotators": k_mean, "harmonic_mean_annotators": k_harm,
        "k_counts": {int(k): int((ks == k).sum()) for k in np.unique(ks)},
    }
    k_min = int(ks.min())
    for name, fn in {"binary": lambda r: (r <= threshold).astype(float), "ordinal": lambda r: r}.items():
        xs = [fn(r) for r in groups]
        xbar = np.array([x.mean() for x in xs])
        sw2 = np.array([x.var(ddof=1) for x in xs])
        grand = float(xbar.mean())
        err_cons = float(np.mean(sw2 / ks))
        sig_tot2 = float(np.mean([np.mean((x - grand) ** 2) for x in xs]))
        sig_b2 = max(0.0, float(np.mean((xbar - grand) ** 2)) - err_cons)
        r1 = float(sig_b2 / sig_tot2) if sig_tot2 > 1e-12 else 0.0
        rk = float(k_harm * r1 / (1.0 + (k_harm - 1.0) * r1)) if (1.0 + (k_harm - 1.0) * r1) > 1e-12 else 0.0
        s_xbar2 = float(np.var(xbar, ddof=1))
        rk_direct = max(0.0, 1.0 - err_cons / s_xbar2) if s_xbar2 > 1e-12 else 0.0

        a_l, b_l = [], []
        for x in xs:
            for u, v in itertools.permutations(x, 2):
                a_l.append(u)
                b_l.append(v)
        r1_pair_legacy = float(np.corrcoef(a_l, b_l)[0, 1]) if len(a_l) > 1 else np.nan

        xb_p = np.array([x[:k_min].mean() for x in xs])
        sw_p = np.array([x[:k_min].var(ddof=1) for x in xs])
        gp = float(xb_p.mean())
        sig_b_p = max(0.0, float(np.mean((xb_p - gp) ** 2)) - float(sw_p.mean()) / k_min)
        sig_t_p = float(np.mean([np.mean((x[:k_min] - gp) ** 2) for x in xs]))
        r1_prefix = float(sig_b_p / sig_t_p) if sig_t_p > 1e-12 else 0.0

        out[name] = {
            "r1_single_annotator": r1,
            "rk_consensus": rk,
            "rk_consensus_direct_var": rk_direct,
            "rho_max": float(np.sqrt(max(rk, 0.0))),
            "ess_max": float(1.0 / (1.0 - min(rk, 0.999))),
            "r1_pair_weighted_legacy": r1_pair_legacy,
            "r1_unconditional_prefix": r1_prefix,
        }
    return out


def manski_binary_bounds(tp_p: int, fp_p: int, tn_p: int, fn_p: int, y_u: int, c_u: int) -> dict:
    """Exact Manski [worst, best] partial-identification bounds for binary classification metrics
    with known ground-truth defects y_u and cleans c_u among n_u unparsed items."""
    n_tot = tp_p + fp_p + tn_p + fn_p + y_u + c_u
    y_tot = tp_p + fn_p + y_u
    p_min = tp_p / max(tp_p + fp_p + c_u, 1)
    p_max = (tp_p + y_u) / max(tp_p + fp_p + y_u, 1)
    r_min = tp_p / max(y_tot, 1)
    r_max = (tp_p + y_u) / max(y_tot, 1)
    a_min = (tp_p + tn_p) / max(n_tot, 1)
    a_max = (tp_p + tn_p + y_u + c_u) / max(n_tot, 1)
    jr_min = (tp_p + fp_p) / max(n_tot, 1)
    jr_max = (tp_p + fp_p + y_u + c_u) / max(n_tot, 1)
    return {
        "precision_manski_lo": float(p_min), "precision_manski_hi": float(p_max),
        "recall_manski_lo": float(r_min), "recall_manski_hi": float(r_max),
        "accuracy_manski_lo": float(a_min), "accuracy_manski_hi": float(a_max),
        "judge_rate_manski_lo": float(jr_min), "judge_rate_manski_hi": float(jr_max),
    }


def verifiable_validation(v: pd.DataFrame, jd: pd.DataFrame, thr: int) -> pd.DataFrame:
    """Validate verifiable judges reporting BOTH parsed-only metrics and unconditional end-to-end
    metrics + exact Manski [worst, best] bounds for MNAR parse failures."""
    s = jd[(jd.kind == "score") & (jd.protocol == "verify")]
    rows = []
    for j, g in s.groupby("judge"):
        d = v.merge(g[["item_id", "score", "p_defect", "parse_ok"]], on="item_id")
        keys = ["domain", "generator"] if {"domain", "generator"}.issubset(d.columns) else ["source"]
        subsets = [("all", d)] + [("/".join(map(str, k if isinstance(k, tuple) else (k,))), x)
                                  for k, x in d.groupby(keys)]
        for src, sub in subsets:
            ok = sub[sub.parse_ok.astype(bool) & sub.score.notna()]
            unp = sub[~(sub.parse_ok.astype(bool) & sub.score.notna())]
            if len(ok) < 20 or ok.y.nunique() < 2:
                continue
            flag = (ok.score <= thr).astype(int)
            tp = int(((flag == 1) & (ok.y == 1)).sum())
            fp = int(((flag == 1) & (ok.y == 0)).sum())
            tn = int(((flag == 0) & (ok.y == 0)).sum())
            fn = int(((flag == 0) & (ok.y == 1)).sum())
            y_u = int((unp.y == 1).sum())
            c_u = int((unp.y == 0).sum())
            bounds = manski_binary_bounds(tp, fp, tn, fn, y_u, c_u)
            rows.append({
                "judge": j, "source": src,
                "n": len(ok), "n_total": len(sub), "n_unparsed": len(unp),
                "parse_rate": float(len(ok) / max(len(sub), 1)),
                "unparsed_defect_rate": float(unp.y.mean()) if len(unp) else np.nan,
                "auroc": float(roc_auc_score(ok.y, ok.p_defect)),
                "accuracy": float((flag == ok.y).mean()),
                "precision": tp / max(tp + fp, 1),
                "recall": tp / max(tp + fn, 1),
                "recall_end_to_end": tp / max(int(sub.y.sum()), 1),
                "ece": ece(ok.p_defect.values.astype(float), ok.y.values),
                "judge_defect_rate": float(ok.p_defect.mean()),
                "true_defect_rate": float(ok.y.mean()),
                "true_defect_rate_total": float(sub.y.mean()),
                **bounds,
            })
    return pd.DataFrame(rows)
