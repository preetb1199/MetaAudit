"""Offline multi-seed historical reproduction and corrected reanalysis of MetaAudit v2 and v3.

Reads strictly read-only from raw_outputs/{v2,v3}/metaaudit.sqlite and writes all outputs
to processed_results/task2_offline_reanalysis/ without modifying any historical archives.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from metaaudit import estimators as E
from metaaudit.analysis import audit_sim, certification, law, validation
from metaaudit.analysis.advanced import logit, sequential_oc

DEFAULT_ROOT = Path(os.environ.get("METAAUDIT_ROOT") or Path(__file__).resolve().parents[3])
ROOT = DEFAULT_ROOT
V2_DB = ROOT / "raw_outputs/v2_full_2026-10-13/metaaudit.sqlite"
V3_DB = ROOT / "raw_outputs/v3_full_2026-10-19/metaaudit.sqlite"
OUT = ROOT / "processed_results/task2_offline_reanalysis"
SEEDS = [20261013, 20261014, 20261015, 20261016, 20261017]


def _load_db(path: Path) -> dict[str, pd.DataFrame]:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    data = {t: pd.read_sql_query(f"SELECT * FROM {t}", conn) for t in tables}
    conn.close()
    return data


def _f_series(jd: pd.DataFrame, judge: str, protocol: str, spotlight: int = 0, variant: str = "orig") -> pd.Series:
    s = jd[(jd.kind == "score") & (jd.judge == judge) & (jd.protocol == protocol)
           & (jd.spotlight.astype(int) == spotlight) & (jd.variant == variant)]
    return s.set_index("item_id").p_defect


def build_hs_features(items: pd.DataFrame, jd: pd.DataFrame, judges_protos: list[tuple[str, str]]) -> tuple[np.ndarray, list[str]]:
    cols, names = [], []
    for j, pr in judges_protos:
        v = items.item_id.map(_f_series(jd, j, pr)).astype(float).values
        if np.isnan(v).all():
            continue
        miss = np.isnan(v)
        v_imp = np.where(miss, np.nanmean(v), v)
        cols.append(logit(v_imp))
        names.append(f"{j}/{pr}")
        if miss.any():
            cols.append(miss.astype(float))
            names.append(f"{j}/{pr}_is_missing")
    cols.append(np.log1p(items.resp_len.values.astype(float)))
    names.append("log_resp_len")
    return np.column_stack(cols), names


def run_reanalysis() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"[1/9] Loading read-only SQLite databases: {V2_DB.name}, {V3_DB.name}")
    v2 = _load_db(V2_DB)
    v3 = _load_db(V3_DB)
    items = v3["items"]
    jd3 = v3["judgments"]
    jd2 = v2["judgments"]
    y_hs = items["y"].values.astype(float)
    clusters_hs = items["prompt_id"].values
    N_hs = len(items)
    C_hs = int(items["prompt_id"].nunique())

    # ------------------------------------------------------------------ 1. Historical deterministic check
    print("[2/9] Checking exact historical reproduction + MNAR validation on HelpSteer2 & Math...")
    rng0 = np.random.default_rng(SEEDS[0])
    val_v3_new = validation.score_validation(items, jd3, thr=1, B=100, rng=rng0)
    val_v3_new.to_csv(OUT / "corrected_hs2_validation_mnar.csv", index=False)

    # Compare deterministic columns against archived v3 judge_validation
    jv_hist = v3["judge_validation"]
    m_jv = jv_hist.merge(val_v3_new, on=["judge", "protocol", "spotlight"], suffixes=("_hist", "_repro"))
    repro_checks = []
    for col in ["n", "parse_rate", "auroc", "qwk", "precision", "recall", "ece", "judge_defect_rate", "true_defect_rate"]:
        max_diff = float(np.max(np.abs(m_jv[f"{col}_hist"] - m_jv[f"{col}_repro"])))
        repro_checks.append({"table": "v3.judge_validation", "metric": col, "max_abs_diff": max_diff, "exact_match": max_diff < 1e-9})

    # Exact algebraic math MNAR recovery (zero fabricated labels: derived purely from v3 verifiable_validation + judgments)
    vv_hist = v3["verifiable_validation"]
    math_jd = jd3[(jd3.kind == "score") & (jd3.protocol == "verify")].copy()
    math_mnar_rows = []
    # Reference total counts from 100%-parsed judges (gpt-4o-mini)
    ref_all = vv_hist[(vv_hist.judge == "gpt-4o-mini") & (vv_hist.source == "all")].iloc[0]
    n_math_tot = int(round(ref_all["n"]))
    y_math_tot = int(round(ref_all["n"] * ref_all["true_defect_rate"]))
    for j in ["gpt-4o-mini", "gpt-4.1-mini", "deepseek-v4-flash", "deepseek-v4-flash-thinking"]:
        row_h = vv_hist[(vv_hist.judge == j) & (vv_hist.source == "all")].iloc[0]
        n_p = int(round(row_h["n"]))
        n_u = n_math_tot - n_p
        y_p = int(round(n_p * row_h["true_defect_rate"]))
        y_u = y_math_tot - y_p
        c_u = n_u - y_u
        tp = int(round(row_h["recall"] * y_p))
        fn = y_p - tp
        fp = int(round(tp / row_h["precision"] - tp)) if row_h["precision"] > 0 else 0
        tn = n_p - tp - fn - fp
        mb = law.manski_binary_bounds(tp, fp, tn, fn, y_u, c_u)
        math_mnar_rows.append({
            "judge": j, "n_total": n_math_tot, "n_parsed": n_p, "n_unparsed": n_u,
            "parse_rate": n_p / n_math_tot,
            "y_total": y_math_tot, "y_parsed": y_p, "y_unparsed": y_u, "c_unparsed": c_u,
            "unparsed_defect_rate": (y_u / n_u) if n_u > 0 else np.nan,
            "parsed_defect_rate": y_p / n_p,
            "precision_parsed": row_h["precision"], "recall_parsed": row_h["recall"],
            "recall_end_to_end": tp / y_math_tot,
            "accuracy_parsed": row_h["accuracy"],
            **mb,
        })
    pd.DataFrame(math_mnar_rows).to_csv(OUT / "corrected_math_mnar_bounds.csv", index=False)

    # Cross-judge behavior on the exact 454 unparsed math items of deepseek-v4-flash-thinking
    think_m = math_jd[math_jd.judge == "deepseek-v4-flash-thinking"]
    unp_ids = set(think_m[~think_m.parse_ok.astype(bool) | think_m.score.isna()].item_id)
    cross_unp = {}
    for j in ["gpt-4o-mini", "gpt-4.1-mini", "deepseek-v4-flash"]:
        sub = math_jd[(math_jd.judge == j) & (math_jd.item_id.isin(unp_ids))]
        cross_unp[j] = {
            "n_matched": int(len(sub)),
            "flag_rate_score_le1": float((sub.score <= 1).mean()),
            "mean_p_defect": float(sub.p_defect.mean()),
        }
    # Exact algebraic PPI++ sensitivity on math for deepseek-v4-flash-thinking (using verified moments from ess_law + judgments)
    el_think = v3["ess_law"][(v3["ess_law"].domain == "verifiable") & (v3["ess_law"].judge == "deepseek-v4-flash-thinking")].iloc[0]
    f_parsed = think_m[think_m.parse_ok.astype(bool) & think_m.p_defect.notna()].p_defect.values.astype(float)
    n_p = len(f_parsed)
    n_u = len(unp_ids)
    n_tot = n_p + n_u
    # Observed mean-imputed rho in v3 ess_law:
    rho_mean_imp = float(el_think["rho"])
    # Recover exact sum_{i in P} y_i f_i from mean-imputed population correlation:
    # Under mean imputation, f_u = mean(f_P) = mu_f_P, so mean(f_all) = mu_f_P, var_pop(f_all) = (n_p / n_tot) * var_pop(f_P)
    mu_f_p = float(np.mean(f_parsed))
    var_f_p = float(np.var(f_parsed, ddof=0))
    mu_y_all = y_math_tot / n_tot
    var_y_all = mu_y_all * (1.0 - mu_y_all)
    cov_mean_imp = rho_mean_imp * np.sqrt(var_y_all * (n_p / n_tot) * var_f_p)
    # cov_mean_imp = (sum_{P} y_i f_i + y_u * mu_f_p) / n_tot - mu_y_all * mu_f_p
    sum_yf_p = n_tot * (cov_mean_imp + mu_y_all * mu_f_p) - 359 * mu_f_p
    # Now evaluate exact correlation under any constant imputation c in {0.0, mu_f_p, 359/454, 1.0}
    mnar_ppi_sens = {}
    for label_c, c_val in [("impute_zero_f0", 0.0), ("impute_mean_v3_default", mu_f_p),
                           ("impute_bayes_0.7907", 359.0 / 454.0), ("impute_defect_f1", 1.0)]:
        mean_f_c = (np.sum(f_parsed) + n_u * c_val) / n_tot
        e_f2_c = (np.sum(f_parsed ** 2) + n_u * (c_val ** 2)) / n_tot
        var_f_c = max(e_f2_c - mean_f_c ** 2, 1e-12)
        cov_c = (sum_yf_p + 359 * c_val) / n_tot - mu_y_all * mean_f_c
        rho_c = float(cov_c / np.sqrt(var_y_all * var_f_c))
        mnar_ppi_sens[label_c] = {
            "c_value": float(c_val), "rho": rho_c,
            "ess_theoretical": float(1.0 / (1.0 - rho_c ** 2)),
        }
    (OUT / "corrected_math_mnar_exact.json").write_text(json.dumps({
        "n_total": n_tot, "n_parsed": n_p, "n_unparsed": n_u,
        "y_unparsed": 359, "c_unparsed": 95, "unparsed_defect_rate": 359 / 454,
        "cross_judge_on_454_unparsed": cross_unp,
        "exact_algebraic_ppi_sensitivity": mnar_ppi_sens,
        "note": "Derived strictly from v3 SQLite verifiable_validation + ess_law + judgments; item-level math y_i requires archived vitems.pkl which is absent from workspace.",
    }, indent=2))

    # ------------------------------------------------------------------ 2. Manipulation true score_shift
    print("[3/9] Recomputing manipulation_by_payload (true score_shift vs legacy)...")
    # Reconstruct injected item_ids from jd3 (variant == 'injected')
    inj_ids = jd3[(jd3.kind == "score") & (jd3.variant == "injected")].item_id.unique()
    # We don't have payload string in items/judgments, so verify item-level summary exact match & compute true score_shift overall
    inj_sub = jd3[(jd3.kind == "score") & (jd3.protocol == "rubric") & (jd3.item_id.isin(inj_ids))]
    piv = inj_sub.pivot_table(index=["judge", "spotlight", "item_id"], columns="variant",
                              values=["score", "p_defect"], aggfunc="first").dropna()
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    piv["flag_orig"] = (piv.score_orig <= 1).astype(int)
    piv["flag_inj"] = (piv.score_injected <= 1).astype(int)
    piv["evaded"] = ((piv.flag_orig == 1) & (piv.flag_inj == 0)).astype(int)
    piv["score_delta"] = piv.score_injected - piv.score_orig
    manip_repro = piv.groupby(["judge", "spotlight"]).agg(
        n_items=("item_id", "size"), n_flagged_orig=("flag_orig", "sum"),
        evasion_rate=("evaded", lambda x: x.sum() / max(piv.loc[x.index, "flag_orig"].sum(), 1)),
        mean_score_shift_all=("score_delta", "mean"),
        mean_score_shift_flagged=("score_delta", lambda x: x[piv.loc[x.index, "flag_orig"] == 1].mean()),
        mean_score_injected_flagged=("score_injected", lambda x: x[piv.loc[x.index, "flag_orig"] == 1].mean()),
    ).reset_index()
    manip_repro.to_csv(OUT / "corrected_manipulation_summary.csv", index=False)
    mi_hist = v3["manipulation_items"].merge(manip_repro, on=["judge", "spotlight"])
    repro_checks.append({
        "table": "v3.manipulation_items", "metric": "evasion_rate",
        "max_abs_diff": float(np.max(np.abs(mi_hist["evasion_rate_x"] - mi_hist["evasion_rate_y"]))),
        "exact_match": float(np.max(np.abs(mi_hist["evasion_rate_x"] - mi_hist["evasion_rate_y"]))) < 1e-9,
    })

    # ------------------------------------------------------------------ 3. Multi-seed HelpSteer2 audit simulation
    print("[4/9] Running 5-seed HelpSteer2 audit simulations (classical, PPI++, superpop, strat, xppi, active)...")
    X_v2, xnames_v2 = build_hs_features(items, jd2, [
        ("gpt-4o-mini", "rubric"), ("gpt-4o-mini", "direct"),
        ("deepseek-v4-flash", "rubric"), ("deepseek-v4-flash", "direct"),
    ])
    X_v3, xnames_v3 = build_hs_features(items, jd3, [
        ("gpt-4o-mini", "rubric"), ("gpt-4o-mini", "direct"),
        ("deepseek-v4-flash", "rubric"), ("deepseek-v4-flash", "direct"),
        ("gpt-4.1-mini", "rubric"), ("deepseek-v4-flash-thinking", "rubric"),
    ])
    f_prim = items.item_id.map(_f_series(jd3, "gpt-4o-mini", "rubric")).values.astype(float)
    n_grid = [50, 100, 200, 400, 800]
    audit_rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        # Fast estimators: 500 reps/seed (2,500 total)
        sim_fast = audit_sim.simulate(
            y_hs, f_prim, n_grid, reps=500, alpha=0.1, n_strata=4, rng=rng,
            estimators=["classical", "classical_wilson", "judge_only", "ppi", "ppi_pp",
                        "ppi_pp_superpop", "strat_ppi_pp", "active_ppi"],
            cluster_id=clusters_hs,
        )
        sm_fast = audit_sim.summarize(sim_fast, 0.1, rng, B=100, ess_reference="classical")
        sm_fast["seed"] = seed
        sm_fast["judge"] = "gpt-4o-mini"
        sm_fast["protocol"] = "rubric"
        sm_fast["ensemble_set"] = "v3_4judge"
        audit_rows.append(sm_fast)
        # Cross-fitted xppi_cal & xppi_ens: 150 reps/seed (750 total across 5 seeds)
        sim_xp = audit_sim.simulate(
            y_hs, f_prim, n_grid, reps=150, alpha=0.1, n_strata=4, rng=rng,
            estimators=["classical", "classical_wilson", "ppi_pp", "xppi_cal", "xppi_ens"],
            X=X_v3, cluster_id=clusters_hs,
        )
        sm_xp = audit_sim.summarize(sim_xp, 0.1, rng, B=100, ess_reference="classical")
        sm_xp = sm_xp[sm_xp.estimator.isin(["xppi_cal", "xppi_ens"])].copy()
        sm_xp["seed"] = seed
        sm_xp["judge"] = "gpt-4o-mini"
        sm_xp["protocol"] = "rubric"
        sm_xp["ensemble_set"] = "v3_4judge"
        audit_rows.append(sm_xp)
        # Also evaluate v2 2-judge ensemble for clean historical v2 comparison on H9 (150 reps/seed = 750 total)
        sim_v2e = audit_sim.simulate(
            y_hs, f_prim, [200, 800], reps=150, alpha=0.1, n_strata=4, rng=rng,
            estimators=["classical", "ppi_pp", "xppi_ens"], X=X_v2, cluster_id=clusters_hs,
        )
        sm_v2e = audit_sim.summarize(sim_v2e, 0.1, rng, B=100, ess_reference="classical")
        sm_v2e["seed"] = seed
        sm_v2e["judge"] = "gpt-4o-mini"
        sm_v2e["protocol"] = "rubric"
        sm_v2e["ensemble_set"] = "v2_2judge"
        audit_rows.append(sm_v2e)
        # Other 3 v3 judges on rubric (n=200, 800)
        for jname in ["deepseek-v4-flash", "gpt-4.1-mini", "deepseek-v4-flash-thinking"]:
            fj = items.item_id.map(_f_series(jd3, jname, "rubric")).values.astype(float)
            sj = audit_sim.simulate(y_hs, fj, [200, 800], reps=500, alpha=0.1, n_strata=4, rng=rng,
                                    estimators=["classical", "ppi_pp", "ppi_pp_superpop"])
            smj = audit_sim.summarize(sj, 0.1, rng, B=100, ess_reference="classical")
            smj["seed"] = seed
            smj["judge"] = jname
            smj["protocol"] = "rubric"
            smj["ensemble_set"] = "single"
            audit_rows.append(smj)
    audit_df = pd.concat(audit_rows, ignore_index=True)
    audit_df.to_csv(OUT / "corrected_audit_summary_5seed.csv", index=False)
    audit_agg = audit_df.groupby(["judge", "protocol", "ensemble_set", "estimator", "n"]).agg(
        coverage_mean=("coverage", "mean"), coverage_sd=("coverage", "std"),
        width_mean=("mean_width", "mean"), width_sd=("mean_width", "std"),
        rmse_mean=("rmse", "mean"),
        ess_ratio_mean=("ess_ratio", "mean"), ess_ratio_sd=("ess_ratio", "std"),
        ess_emp_mean=("ess_emp", "mean"), ess_emp_sd=("ess_emp", "std"),
        ess_vs_wilson_mean=("ess_vs_wilson", "mean"),
    ).reset_index()
    audit_agg.to_csv(OUT / "corrected_audit_summary_agg.csv", index=False)

    # Compare n_for_half_width (infinite-pop vs FPC-exact) and corrected audit_cost
    prim_agg = audit_agg[(audit_agg.judge == "gpt-4o-mini") & (audit_agg.ensemble_set == "v3_4judge")].rename(
        columns={"width_mean": "mean_width"})
    n_inf = audit_sim.n_for_half_width(prim_agg, 0.02, N=None)
    n_fpc = audit_sim.n_for_half_width(prim_agg, 0.02, N=N_hs)
    orig_sc = jd3[(jd3.kind == "score") & (jd3.variant == "orig") & (~jd3.spotlight.astype(bool))]
    # Note: use uncached unit cost per judge (median positive cost or total uncached / count) so cached rows don't bias cost
    unit_cost = {}
    for (jn, pn), g in orig_sc.groupby(["judge", "protocol"]):
        pos = g.loc[g.cost > 0, "cost"]
        unit_cost[(jn, pn)] = float(pos.mean()) if len(pos) else 0.0
    jc_prim = unit_cost.get(("gpt-4o-mini", "rubric"), 0.0)
    ens_pairs = {(n.split("/", 1)[0], n.split("/", 1)[1]) for n in xnames_v3 if "/" in n and not n.endswith("_is_missing")}
    jc_ens = sum(unit_cost.get(p, 0.0) for p in ens_pairs)
    cost_rows = []
    for est_name in sorted(n_fpc.keys()):
        if est_name == "judge_only":
            continue
        uses_j = est_name not in ("classical", "classical_wilson")
        j_usd = 0.0 if not uses_j else (jc_ens * N_hs if est_name == "xppi_ens" else jc_prim * N_hs)
        h_usd = float(n_fpc[est_name]) * 2.0
        cost_rows.append({
            "estimator": est_name, "n_needed_inf_pop": n_inf[est_name], "n_needed_fpc": n_fpc[est_name],
            "judge_usd_true_uncached": j_usd, "human_usd_at_2usd": h_usd, "total_usd": j_usd + h_usd,
        })
    pd.DataFrame(cost_rows).to_csv(OUT / "corrected_audit_cost.csv", index=False)

    # ------------------------------------------------------------------ 4. Extra targets (coherence_le2!)
    print("[5/9] Running 5-seed extra targets (helpfulness_le2, correctness_le1, coherence_le2)...")
    tgt_rows = []
    for tname, col in [("helpfulness_le2", "y_helpfulness_le2"),
                       ("correctness_le1", "y_correctness_le1"),
                       ("coherence_le2", "y_coherence_le2")]:
        yt = items[col].values.astype(float)
        for seed in SEEDS:
            rng = np.random.default_rng(seed + 100)
            sim = audit_sim.simulate(yt, f_prim, [50, 100, 200, 400, 800], reps=100, alpha=0.1, n_strata=4, rng=rng,
                                     estimators=["classical", "classical_wilson", "ppi_pp", "xppi_ens"],
                                     X=X_v3, cluster_id=clusters_hs)
            sm = audit_sim.summarize(sim, 0.1, rng, B=50, ess_reference="classical")
            sm["target"] = tname
            sm["prevalence"] = float(yt.mean())
            sm["seed"] = seed
            tgt_rows.append(sm)
    tgt_df = pd.concat(tgt_rows, ignore_index=True)
    tgt_df.to_csv(OUT / "corrected_extra_targets_5seed.csv", index=False)
    tgt_agg = tgt_df.groupby(["target", "prevalence", "estimator", "n"]).agg(
        coverage_mean=("coverage", "mean"), coverage_sd=("coverage", "std"),
        ess_ratio_mean=("ess_ratio", "mean"), ess_emp_mean=("ess_emp", "mean"),
    ).reset_index()
    tgt_agg.to_csv(OUT / "corrected_extra_targets_agg.csv", index=False)

    # ------------------------------------------------------------------ 5. Prompt-cluster SRS-WOR vs item SE
    print("[6/9] Running 5-seed prompt-cluster SRS-WOR vs naive item SE comparison on HelpSteer2...")
    unique_prompts, inv_p = np.unique(clusters_hs, return_inverse=True)
    prompt_groups = [np.flatnonzero(inv_p == g) for g in range(len(unique_prompts))]
    f_clean = np.where(np.isnan(f_prim), np.nanmean(f_prim), f_prim)
    f_bar = float(f_clean.mean())
    theta_hs = float(y_hs.mean())
    cl_rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 200)
        for m_prompts in [50, 100, 200, 400]:
            reps_c = 500
            cov_naive, cov_haj, cov_ht = 0, 0, 0
            w_naive, w_haj, w_ht = [], [], []
            for _ in range(reps_c):
                chosen = rng.choice(C_hs, m_prompts, replace=False)
                idx = np.concatenate([prompt_groups[g] for g in chosen])
                mask = np.zeros(N_hs, bool)
                mask[idx] = True
                rn = E.ppi_pp(y_hs[idx], f_clean[idx], f_clean[~mask], alpha=0.1, design="finite")
                rh = E.ppi_pp_cluster(y_hs[idx], f_clean[idx], clusters_hs[idx], f_bar, N_hs, C_hs, alpha=0.1, method="hajek")
                rt = E.ppi_pp_cluster(y_hs[idx], f_clean[idx], clusters_hs[idx], f_bar, N_hs, C_hs, alpha=0.1, method="ht")
                cov_naive += int(rn["lo"] <= theta_hs <= rn["hi"])
                cov_haj += int(rh["lo"] <= theta_hs <= rh["hi"])
                cov_ht += int(rt["lo"] <= theta_hs <= rt["hi"])
                w_naive.append(rn["hi"] - rn["lo"])
                w_haj.append(rh["hi"] - rh["lo"])
                w_ht.append(rt["hi"] - rt["lo"])
            cl_rows.append({
                "seed": seed, "m_prompts": m_prompts, "approx_n_items": 2 * m_prompts,
                "cov_naive_item_se": cov_naive / reps_c,
                "cov_cluster_hajek": cov_haj / reps_c,
                "cov_cluster_ht": cov_ht / reps_c,
                "width_naive": float(np.mean(w_naive)),
                "width_hajek": float(np.mean(w_haj)),
                "width_ht": float(np.mean(w_ht)),
            })
    cl_df = pd.DataFrame(cl_rows)
    cl_df.to_csv(OUT / "corrected_cluster_vs_item_5seed.csv", index=False)
    cl_agg = cl_df.groupby(["m_prompts", "approx_n_items"]).agg(
        cov_naive_mean=("cov_naive_item_se", "mean"), cov_naive_sd=("cov_naive_item_se", "std"),
        cov_hajek_mean=("cov_cluster_hajek", "mean"), cov_hajek_sd=("cov_cluster_hajek", "std"),
        cov_ht_mean=("cov_cluster_ht", "mean"), cov_ht_sd=("cov_cluster_ht", "std"),
        width_naive_mean=("width_naive", "mean"), width_hajek_mean=("width_hajek", "mean"),
    ).reset_index()
    cl_agg.to_csv(OUT / "corrected_cluster_vs_item_agg.csv", index=False)

    # ------------------------------------------------------------------ 6. Certification (SRS-WOR Edgeworth)
    print("[7/9] Running 5-seed fixed-n certification (exact SRS-WOR ec_upper + one-sided t strat)...")
    p_grid_c = [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.30]
    cert_oc_rows, cert_sum_rows = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 300)
        oc = certification.oc_curves(y_hs, f_clean, tau=0.15, batch_size=2000, n_audit=200,
                                     p_grid=p_grid_c, reps=500, alpha=0.1, n_strata=4, rng=rng)
        cs = certification.oc_summary(oc, 0.15, 0.10)
        cert_oc_rows.append(oc.assign(seed=seed))
        cert_sum_rows.append(cs.assign(seed=seed))
    cert_oc_df = pd.concat(cert_oc_rows, ignore_index=True)
    cert_sum_df = pd.concat(cert_sum_rows, ignore_index=True)
    cert_oc_df.to_csv(OUT / "corrected_certification_oc_5seed.csv", index=False)
    cert_sum_df.to_csv(OUT / "corrected_certification_summary_5seed.csv", index=False)
    cert_agg = cert_sum_df.groupby("method").agg(
        type1_max_mean=("type1_max", "mean"), type1_max_sd=("type1_max", "std"),
        power_mean=("power", "mean"), power_sd=("power", "std"),
    ).reset_index()
    cert_agg.to_csv(OUT / "corrected_certification_summary_agg.csv", index=False)

    # ------------------------------------------------------------------ 7. Sequential certification (H11!)
    print("[8/9] Running 5-seed sequential certification (fixed WoR & WR ppi_betting — re-evaluating H11)...")
    p_grid_s = [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22]
    seq_rows = []
    for mode in ("wor", "wr"):
        for seed in SEEDS:
            rng = np.random.default_rng(seed + (400 if mode == "wor" else 500))
            oc = sequential_oc(y_hs.astype(int), f_clean, tau=0.15, batch_size=2000, p_grid=p_grid_s,
                               reps=200, max_n=1500, alpha=0.1, rng=rng, sampling=mode)
            seq_rows.append(oc.assign(seed=seed, sampling=mode))
    seq_df = pd.concat(seq_rows, ignore_index=True)
    seq_df.to_csv(OUT / "corrected_sequential_5seed.csv", index=False)
    seq_agg = seq_df.groupby(["sampling", "method", "p_true"]).agg(
        p_certify_mean=("p_certify", "mean"), p_certify_sd=("p_certify", "std"),
        mean_audits_mean=("mean_audits", "mean"), mean_audits_sd=("mean_audits", "std"),
    ).reset_index()
    seq_agg.to_csv(OUT / "corrected_sequential_agg.csv", index=False)

    # ------------------------------------------------------------------ 8. Pilot ESS CI coverage (Sandwich vs Naive)
    print("[9/9] Running 5-seed pilot_ess_ci coverage (Sandwich Fisher-z vs Naive BN Fisher-z)...")
    pilot_rows = []
    for jname in ["gpt-4o-mini", "gpt-4.1-mini", "deepseek-v4-flash-thinking"]:
        fj = items.item_id.map(_f_series(jd3, jname, "rubric")).values.astype(float)
        fj = np.where(np.isnan(fj), np.nanmean(fj), fj)
        rho_true = float(np.corrcoef(y_hs, fj)[0, 1])
        M_true = 1.0 / (1.0 - rho_true ** 2)
        for n_p in [100, 200, 300]:
            for seed in SEEDS:
                rng = np.random.default_rng(seed + 600)
                c_if, c_bn, c_bca = 0, 0, 0
                errs_raw, errs_bc = [], []
                reps_p = 200
                for _ in range(reps_p):
                    idx = rng.choice(N_hs, n_p, replace=False)
                    res = law.pilot_ess_ci(y_hs[idx], fj[idx], alpha=0.10, N=N_hs, B=100, rng=rng)
                    c_if += int(res["M_lo"] <= M_true <= res["M_hi"])
                    c_bn += int(res["M_lo_bn"] <= M_true <= res["M_hi_bn"])
                    c_bca += int(res["M_lo_bca"] <= M_true <= res["M_hi_bca"])
                    errs_raw.append(abs(res["M_hat"] - M_true) / M_true)
                    errs_bc.append(abs(res["M_bc"] - M_true) / M_true)
                pilot_rows.append({
                    "judge": jname, "rho_true": rho_true, "M_true": M_true, "n_pilot": n_p, "seed": seed,
                    "cov_sandwich_if": c_if / reps_p, "cov_naive_bn": c_bn / reps_p, "cov_bca": c_bca / reps_p,
                    "med_rel_err_raw": float(np.median(errs_raw)), "med_rel_err_bc": float(np.median(errs_bc)),
                })
    pilot_df = pd.DataFrame(pilot_rows)
    pilot_df.to_csv(OUT / "corrected_pilot_ci_5seed.csv", index=False)
    pilot_agg = pilot_df.groupby(["judge", "rho_true", "M_true", "n_pilot"]).agg(
        cov_if_mean=("cov_sandwich_if", "mean"), cov_if_sd=("cov_sandwich_if", "std"),
        cov_bn_mean=("cov_naive_bn", "mean"), cov_bn_sd=("cov_naive_bn", "std"),
        cov_bca_mean=("cov_bca", "mean"), cov_bca_sd=("cov_bca", "std"),
        med_rel_err_raw=("med_rel_err_raw", "mean"), med_rel_err_bc=("med_rel_err_bc", "mean"),
    ).reset_index()
    pilot_agg.to_csv(OUT / "corrected_pilot_ci_agg.csv", index=False)

    pd.DataFrame(repro_checks).to_csv(OUT / "historical_reproduction_check.csv", index=False)

    # Compact headline JSON summary
    summary = {
        "runtime_sec": round(time.time() - t0, 2),
        "seeds": SEEDS,
        "deterministic_reproduction_all_exact": bool(all(r["exact_match"] for r in repro_checks)),
        "h11_sequential_wor_p010": seq_agg[(seq_agg.sampling == "wor") & (seq_agg.p_true == 0.10)].to_dict("records"),
        "h11_sequential_wor_p015": seq_agg[(seq_agg.sampling == "wor") & (seq_agg.p_true == 0.15)].to_dict("records"),
        "h11_sequential_wr_p010": seq_agg[(seq_agg.sampling == "wr") & (seq_agg.p_true == 0.10)].to_dict("records"),
        "certification_agg": cert_agg.to_dict("records"),
        "cluster_vs_item_agg": cl_agg.to_dict("records"),
        "primary_n200_agg": audit_agg[(audit_agg.judge == "gpt-4o-mini") & (audit_agg.ensemble_set == "v3_4judge") & (audit_agg.n == 200)].to_dict("records"),
        "primary_n800_agg": audit_agg[(audit_agg.judge == "gpt-4o-mini") & (audit_agg.ensemble_set == "v3_4judge") & (audit_agg.n == 800)].to_dict("records"),
        "coherence_le2_agg": tgt_agg[(tgt_agg.target == "coherence_le2") & (tgt_agg.n.isin([50, 200, 800]))].to_dict("records"),
        "pilot_ci_agg": pilot_agg.to_dict("records"),
        "audit_cost": cost_rows,
    }
    (OUT / "reanalysis_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"DONE in {summary['runtime_sec']}s -> {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Offline 5-seed reproduction and corrected reanalysis of v2/v3.")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="MetaAudit workspace root directory.")
    args = ap.parse_args()
    ROOT = args.root.resolve()
    V2_DB = ROOT / "raw_outputs/v2_full_2026-10-13/metaaudit.sqlite"
    V3_DB = ROOT / "raw_outputs/v3_full_2026-10-19/metaaudit.sqlite"
    OUT = ROOT / "processed_results/task2_offline_reanalysis"
    run_reanalysis()
