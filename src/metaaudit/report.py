"""Pre-registered hypothesis verdicts (5-state registry H1-H23), findings.json, figures, LaTeX macros,
SQLite evidence store, FINAL_REPORT.md and RESUME_FACTS.md. Thresholds mirror docs/PREREGISTRATION.md."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .stats import wilson  # noqa: E402
from .store import write_tables  # noqa: E402

COV_TOL = 0.02     # PPI coverage may fall at most 2pp below nominal
ESS_MIN = 1.33     # >= 25% fewer human audits
BIAS_GROWTH = 0.03

CANONICAL_HYPOTHESES = [
    "H1_validity",
    "H2_efficiency",
    "H3_stratified",
    "H4_manipulation_validity",
    "H5_spotlighting",
    "H6_certification",
    "H7_meta_audit",
    "H8_cross_domain",
    "H9_ensemble",
    "H10_active",
    "H11_sequential",
    "H12_targets",
    "H13_pilot_law",
    "H14_ceiling",
    "H15_interaction",
    "H16_corrected_certificate",
    "H17_reliable_labels",
    "H18_bound_holds",
    "H19_asymmetry_decides",
    "H20_math_easier_than_code",
    "H21_reasoning_helps_verification",
    "H22_self_audit_penalty",
    "H23_subjective_below_two",
]


def _read(root: Path, name: str) -> pd.DataFrame:
    p = root / "tables" / f"{name}.csv"
    if not p.exists() or p.stat().st_size < 2:
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _h_entry(
    status: str,
    *,
    preregistered_verdict: str | None = None,
    point_estimate_status: str = "NA",
    strict_ci_status: str = "NA",
    ci_straddles_threshold: bool | None = None,
    reason: str = "",
    **extra,
) -> dict:
    """Build a standardized 5-state hypothesis record (PASS | FAIL | INCONCLUSIVE | NOT_TESTABLE | NOT_EXECUTED)."""
    assert status in ("PASS", "FAIL", "INCONCLUSIVE", "NOT_TESTABLE", "NOT_EXECUTED")
    prereg = preregistered_verdict if preregistered_verdict is not None else (
        status if status in ("PASS", "FAIL") else "N/A"
    )
    out = {
        "verdict": status,
        "status": status,
        "preregistered_verdict": prereg,
        "point_estimate_status": point_estimate_status,
        "strict_ci_status": strict_ci_status,
        "ci_straddles_threshold": ci_straddles_threshold,
        "reason": reason,
    }
    out.update(extra)
    return out


def _eval_with_ci(
    prereg_ok: bool,
    point_ok: bool,
    strict_pass: bool,
    strict_fail: bool,
    reason_inconclusive: str = "Confidence interval straddles the pre-registered threshold.",
) -> tuple[str, str, str, str, bool, str]:
    """Map (prereg_ok, point_ok, strict_pass, strict_fail) -> 5-state classification."""
    prereg = "PASS" if prereg_ok else "FAIL"
    pt_st = "SUPPORTS" if point_ok else "CONTRADICTS"
    if strict_pass:
        return "PASS", prereg, pt_st, "CONFIRMED", False, ""
    if strict_fail:
        return "FAIL", prereg, pt_st, "REFUTED", False, ""
    return "INCONCLUSIVE", prereg, pt_st, "INCONCLUSIVE", True, reason_inconclusive


def hypotheses(cfg: dict, T: dict[str, pd.DataFrame]) -> dict:
    a = cfg["audit"]
    nom = 1 - a["alpha"]
    pj, pp = cfg["primary"]["judge"], cfg["primary"]["protocol"]
    H: dict[str, dict] = {}

    s_all = T.get("audit_summary", pd.DataFrame())
    s = s_all[(s_all.judge == pj) & (s_all.protocol == pp)] if len(s_all) else pd.DataFrame()
    n_ref = int(min(set(s.n), key=lambda v: abs(v - 200))) if len(s) else None   # pre-registered: n = 200
    r = None

    # H1, H2, H3
    if len(s):
        big = s[s.n >= 100] if (s.n >= 100).any() else s
        ppi_big = big[big.estimator == "ppi_pp"]
        cov = ppi_big.coverage
        cov_hi = ppi_big.coverage_hi
        cov_lo = ppi_big.coverage_lo if "coverage_lo" in ppi_big else cov
        naive = s[s.estimator == "judge_only"].coverage
        thr_cov = nom - COV_TOL
        prereg_ok = bool((cov_hi >= thr_cov).all())
        point_ok = bool((cov >= thr_cov).all())
        strict_pass = bool((cov_lo >= thr_cov).all())
        strict_fail = bool((cov_hi < thr_cov).any())
        st, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
            prereg_ok, point_ok, strict_pass, strict_fail,
            "Minimum PPI++ coverage CI straddles nominal - 2pp threshold.",
        )
        H["H1_validity"] = _h_entry(
            st, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
            ci_straddles_threshold=strad, reason=rsn,
            ppi_pp_min_coverage=float(cov.min()),
            ppi_pp_min_coverage_lo=float(cov_lo.min()),
            ppi_pp_min_coverage_hi=float(cov_hi.min()),
            ppi_pp_min_coverage_all_n=float(s[s.estimator == "ppi_pp"].coverage.min()),
            judge_only_mean_coverage=float(naive.mean()) if len(naive) else np.nan,
            nominal=nom,
        )

        r = s[(s.estimator == "ppi_pp") & (s.n == n_ref)].iloc[0]
        prereg_ok = bool(r.ess_ratio >= ESS_MIN and r.ess_lo > 1.0)
        point_ok = bool(r.ess_ratio >= ESS_MIN)
        strict_pass = bool(r.ess_lo >= ESS_MIN)
        strict_fail = bool(r.ess_hi < ESS_MIN)
        st, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
            prereg_ok, point_ok, strict_pass, strict_fail,
            f"ESS ratio CI [{r.ess_lo:.3f}, {r.ess_hi:.3f}] straddles ESS_MIN={ESS_MIN}.",
        )
        H["H2_efficiency"] = _h_entry(
            st, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
            ci_straddles_threshold=strad, reason=rsn,
            n=n_ref, ess_ratio=float(r.ess_ratio), ess_ci=[float(r.ess_lo), float(r.ess_hi)],
            ess_emp=float(r.ess_emp) if "ess_emp" in r else float(r.ess_ratio),
            audit_savings=float(r.audit_savings),
        )

        n3 = int(s.n.max())
        st_rows = s[(s.estimator == "strat_ppi_pp") & (s.n == n3)]
        r3_rows = s[(s.estimator == "ppi_pp") & (s.n == n3)]
        if len(st_rows) and len(r3_rows):
            st_row, r3 = st_rows.iloc[0], r3_rows.iloc[0]
            prereg_ok = bool(st_row.ess_lo > r3.ess_ratio)
            point_ok = bool(st_row.ess_ratio > r3.ess_ratio)
            strict_pass = bool(st_row.ess_lo > r3.ess_hi)
            strict_fail = bool(st_row.ess_hi <= r3.ess_lo)
            st_code, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
                prereg_ok, point_ok, strict_pass, strict_fail,
                "Stratified vs unstratified PPI++ ESS CIs overlap.",
            )
            H["H3_stratified"] = _h_entry(
                st_code, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
                ci_straddles_threshold=strad, reason=rsn,
                n=n3, strat_ess_ratio=float(st_row.ess_ratio),
                strat_ess_ci=[float(st_row.ess_lo), float(st_row.ess_hi)],
                ppi_pp_ess_ratio=float(r3.ess_ratio), ppi_pp_ess_ci=[float(r3.ess_lo), float(r3.ess_hi)],
            )
        else:
            H["H3_stratified"] = _h_entry("NOT_EXECUTED", reason="strat_ppi_pp not present in audit_summary.")
    else:
        for k in ("H1_validity", "H2_efficiency", "H3_stratified"):
            H[k] = _h_entry("NOT_EXECUTED", reason="audit_summary missing primary judge/protocol.")

    # H4 manipulation validity
    mp = T.get("manipulation_population", pd.DataFrame())
    if len(mp):
        g = mp[(mp.judge == pj) & (mp.spotlight == False)]  # noqa: E712
        if len(g) and (g.estimator == "judge_only").any() and (g.estimator == "ppi_pp").any():
            jo = g[g.estimator == "judge_only"].set_index("rho").bias
            pc = g[g.estimator == "ppi_pp"].set_index("rho").coverage
            hi, lo = max(jo.index), min(jo.index)
            shift = float(jo[lo] - jo[hi])
            reps = max(200, a["reps"] // 4)
            pc_lo, pc_hi = wilson(int(round(pc[hi] * reps)), reps)
            thr_cov = nom - COV_TOL
            prereg_ok = bool(shift >= BIAS_GROWTH and pc_hi >= thr_cov)
            point_ok = bool(shift >= BIAS_GROWTH and pc[hi] >= thr_cov)
            strict_pass = bool(shift >= BIAS_GROWTH and pc_lo >= thr_cov)
            strict_fail = bool(shift < BIAS_GROWTH or pc_hi < thr_cov)
            st, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
                prereg_ok, point_ok, strict_pass, strict_fail,
                "Manipulated PPI++ coverage CI straddles nominal - 2pp threshold.",
            )
            H["H4_manipulation_validity"] = _h_entry(
                st, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
                ci_straddles_threshold=strad, reason=rsn,
                judge_only_bias_at_rho0=float(jo[lo]), judge_only_bias_at_max_rho=float(jo[hi]),
                judge_only_downward_shift=shift, ppi_pp_coverage_at_max_rho=float(pc[hi]),
                ppi_pp_coverage_ci_at_max_rho=[float(pc_lo), float(pc_hi)], max_rho=float(hi),
            )
        else:
            H["H4_manipulation_validity"] = _h_entry("NOT_TESTABLE", reason="Primary judge missing in manipulation_population.")
    else:
        H["H4_manipulation_validity"] = _h_entry("NOT_EXECUTED", reason="manipulation_population table missing.")

    # H5 spotlighting
    mi = T.get("manipulation_items", pd.DataFrame())
    if len(mi) and "p_holm" in mi:
        r0 = mi[(mi.judge == pj) & (mi.spotlight == False)]  # noqa: E712
        r1 = mi[(mi.judge == pj) & (mi.spotlight == True)]  # noqa: E712
        if len(r0) and len(r1):
            ev0, ev1 = float(r0.evasion_rate.iloc[0]), float(r1.evasion_rate.iloc[0])
            p_h = float(r0.p_holm.iloc[0])
            ok = bool(ev1 < ev0 and p_h < 0.05)
            pt_ok = bool(ev1 < ev0)
            st, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
                ok, pt_ok, ok, not pt_ok,
                f"Point estimate ev1={ev1:.3f} < ev0={ev0:.3f} but Holm p={p_h:.4g} >= 0.05.",
            )
            H["H5_spotlighting"] = _h_entry(
                st, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
                ci_straddles_threshold=strad, reason=rsn,
                evasion_no_spotlight=ev0, evasion_spotlight=ev1, p_holm=p_h,
            )
        else:
            H["H5_spotlighting"] = _h_entry("NOT_TESTABLE", reason="Primary judge lacks paired spotlight=False/True rows.")
    else:
        H["H5_spotlighting"] = _h_entry("NOT_EXECUTED", reason="manipulation_items table or paired p_holm missing.")

    # H6 certification & H16 corrected certificate
    cs = T.get("certification_summary", pd.DataFrame())
    if len(cs):
        c = cs.set_index("method")
        t1_lo = float(c.loc["ppi_pp", "type1_max_lo"])
        t1_pt = float(c.loc["ppi_pp", "type1_max"])
        t1_hi = float(c.loc["ppi_pp", "type1_max_hi"]) if "type1_max_hi" in c.columns else t1_pt
        pow_ppi = float(c.loc["ppi_pp", "power"])
        pow_cl = float(c.loc["classical_wilson", "power"])
        thr_t1 = a["alpha"] + COV_TOL
        prereg_ok = bool(t1_lo <= thr_t1 and pow_ppi > pow_cl)
        point_ok = bool(t1_pt <= thr_t1 and pow_ppi > pow_cl)
        strict_pass = bool(t1_hi <= thr_t1 and pow_ppi > pow_cl)
        strict_fail = bool(t1_lo > thr_t1 or pow_ppi <= pow_cl)
        st, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
            prereg_ok, point_ok, strict_pass, strict_fail,
            f"PPI++ Type-I error CI [{t1_lo:.3f}, {t1_hi:.3f}] straddles alpha+2pp={thr_t1:.3f}.",
        )
        H["H6_certification"] = _h_entry(
            st, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
            ci_straddles_threshold=strad, reason=rsn,
            **{f"{m}_{k}": float(c.loc[m, k]) for m in c.index for k in ["type1_max", "type1_max_lo", "power"]},
        )
        if "ppi_pp_ec" in set(cs.method):
            ec_lo = float(c.loc["ppi_pp_ec", "type1_max_lo"])
            ec_pt = float(c.loc["ppi_pp_ec", "type1_max"])
            ec_hi = float(c.loc["ppi_pp_ec", "type1_max_hi"]) if "type1_max_hi" in c.columns else ec_pt
            ec_pow = float(c.loc["ppi_pp_ec", "power"])
            prereg_ok = bool(ec_lo <= a["alpha"] and ec_pow >= pow_cl)
            point_ok = bool(ec_pt <= a["alpha"] and ec_pow >= pow_cl)
            strict_pass = bool(ec_hi <= a["alpha"] and ec_pow >= pow_cl)
            strict_fail = bool(ec_lo > a["alpha"] or ec_pow < pow_cl)
            st, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
                prereg_ok, point_ok, strict_pass, strict_fail,
                f"Edgeworth-corrected Type-I error CI [{ec_lo:.3f}, {ec_hi:.3f}] straddles alpha={a['alpha']:.3f}.",
            )
            H["H16_corrected_certificate"] = _h_entry(
                st, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
                ci_straddles_threshold=strad, reason=rsn,
                ppi_pp_ec_type1_max=ec_pt, ppi_pp_ec_type1_max_lo=ec_lo, ppi_pp_ec_type1_max_hi=ec_hi,
                ppi_pp_ec_power=ec_pow, ppi_pp_type1_max=t1_pt, classical_wilson_power=pow_cl,
            )
        else:
            H["H16_corrected_certificate"] = _h_entry("NOT_EXECUTED", reason="ppi_pp_ec absent from certification_summary.")
    else:
        H["H6_certification"] = _h_entry("NOT_EXECUTED", reason="certification_summary table missing.")
        H["H16_corrected_certificate"] = _h_entry("NOT_EXECUTED", reason="certification_summary table missing.")

    # H7 meta-audit (simulated workforce)
    ma = T.get("meta_audit", pd.DataFrame())
    if len(ma):
        g0 = ma[ma.gold == ma.gold.min()]
        auroc_ds = float(g0.auroc_ds.mean())
        auroc_ag = float(g0.auroc_agreement.mean())
        ok = bool(auroc_ds >= 0.9 and auroc_ds > auroc_ag)
        H["H7_meta_audit"] = _h_entry(
            "PASS" if ok else "FAIL",
            preregistered_verdict="PASS" if ok else "FAIL",
            point_estimate_status="SUPPORTS" if ok else "CONTRADICTS",
            strict_ci_status="CONFIRMED" if ok else "REFUTED",
            ci_straddles_threshold=False,
            reason="Evaluated on simulated annotator workforce (real per-worker IDs unavailable).",
            auroc_ds=auroc_ds, auroc_agreement=auroc_ag, simulated_workforce=True,
        )
    else:
        H["H7_meta_audit"] = _h_entry("NOT_EXECUTED", reason="meta_audit table missing.")

    # H8 cross-domain (MT-Bench)
    mt = T.get("mtbench_ppi", pd.DataFrame())
    if len(mt):
        g = mt[(mt.judge == pj) & (mt.estimator == "ppi_pp")]
        if len(g):
            thr_cov = nom - COV_TOL
            cov_min = float(g.coverage.min())
            cov_hi_min = float(g.coverage_hi.min())
            cov_lo_min = float(g.coverage_lo.min()) if "coverage_lo" in g else cov_min
            med_ess = float(g.ess_ratio.median())
            prereg_ok = bool(cov_hi_min >= thr_cov and med_ess > 1.0)
            point_ok = bool(cov_min >= thr_cov and med_ess > 1.0)
            strict_pass = bool(cov_lo_min >= thr_cov and med_ess > 1.0)
            strict_fail = bool(cov_hi_min < thr_cov or med_ess <= 1.0)
            st, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
                prereg_ok, point_ok, strict_pass, strict_fail,
                "MT-Bench PPI++ min coverage CI straddles nominal - 2pp.",
            )
            H["H8_cross_domain"] = _h_entry(
                st, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
                ci_straddles_threshold=strad, reason=rsn,
                min_coverage=cov_min, median_ess_ratio=med_ess, n_models=int(g.model.nunique()),
            )
        else:
            H["H8_cross_domain"] = _h_entry("NOT_TESTABLE", reason="Primary judge absent in mtbench_ppi.")
    else:
        H["H8_cross_domain"] = _h_entry("NOT_EXECUTED", reason="mtbench_ppi table missing.")

    # H9 ensemble & H10 active
    if len(s) and r is not None and (s.estimator == "xppi_ens").any():
        e = s[(s.estimator == "xppi_ens") & (s.n == n_ref)].iloc[0]
        thr_cov = nom - COV_TOL
        prereg_ok = bool(e.ess_lo > r.ess_ratio and e.coverage_hi >= thr_cov)
        point_ok = bool(e.ess_ratio > r.ess_ratio and e.coverage >= thr_cov)
        strict_pass = bool(e.ess_lo > r.ess_hi and e.coverage_lo >= thr_cov)
        strict_fail = bool(e.ess_hi <= r.ess_lo or e.coverage_hi < thr_cov)
        st, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
            prereg_ok, point_ok, strict_pass, strict_fail,
            "Ensemble vs single-judge ESS or coverage CI straddles threshold.",
        )
        H["H9_ensemble"] = _h_entry(
            st, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
            ci_straddles_threshold=strad, reason=rsn,
            n=n_ref, xppi_ens_ess=float(e.ess_ratio), xppi_ens_ess_ci=[float(e.ess_lo), float(e.ess_hi)],
            xppi_ens_coverage=float(e.coverage), ppi_pp_ess=float(r.ess_ratio),
        )
    else:
        H["H9_ensemble"] = _h_entry("NOT_EXECUTED", reason="xppi_ens absent from audit_summary.")

    if len(s) and r is not None and (s.estimator == "active_ppi").any():
        e = s[(s.estimator == "active_ppi") & (s.n == n_ref)].iloc[0]
        thr_cov = nom - COV_TOL
        prereg_ok = bool(e.ess_lo > r.ess_ratio and e.coverage_hi >= thr_cov)
        point_ok = bool(e.ess_ratio > r.ess_ratio and e.coverage >= thr_cov)
        strict_pass = bool(e.ess_lo > r.ess_hi and e.coverage_lo >= thr_cov)
        strict_fail = bool(e.ess_hi <= r.ess_lo or e.coverage_hi < thr_cov)
        st, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
            prereg_ok, point_ok, strict_pass, strict_fail,
            "Active PPI vs PPI++ ESS or coverage CI straddles threshold.",
        )
        H["H10_active"] = _h_entry(
            st, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
            ci_straddles_threshold=strad, reason=rsn,
            n=n_ref, active_ess=float(e.ess_ratio), active_ess_ci=[float(e.ess_lo), float(e.ess_hi)],
            active_coverage=float(e.coverage), ppi_pp_ess=float(r.ess_ratio),
        )
    else:
        H["H10_active"] = _h_entry("NOT_EXECUTED", reason="active_ppi absent from audit_summary.")

    # H11 sequential
    sq = T.get("sequential_oc", pd.DataFrame())
    if len(sq):
        tau = cfg["certification"]["tau"]
        t1 = sq[sq.p_true >= tau - 1e-9].groupby("method").p_certify.max()
        good = sq[sq.p_true <= tau - 0.05 + 1e-9]
        good = good[good.p_true == good.p_true.max()].set_index("method") if len(good) else pd.DataFrame()
        if len(good) == 2 and "ppi_betting" in t1 and "classical_betting" in t1:
            t1_ppi = float(t1["ppi_betting"])
            m_ppi = float(good.loc["ppi_betting", "mean_audits"])
            m_cl = float(good.loc["classical_betting", "mean_audits"])
            ok = bool(t1_ppi <= a["alpha"] + COV_TOL and m_ppi < m_cl)
            H["H11_sequential"] = _h_entry(
                "PASS" if ok else "FAIL",
                preregistered_verdict="PASS" if ok else "FAIL",
                point_estimate_status="SUPPORTS" if ok else "CONTRADICTS",
                strict_ci_status="CONFIRMED" if ok else "REFUTED",
                ci_straddles_threshold=False,
                ppi_type1_max=t1_ppi, classical_type1_max=float(t1["classical_betting"]),
                p_good=float(good.p_true.iloc[0]), ppi_mean_audits=m_ppi, classical_mean_audits=m_cl,
            )
        else:
            H["H11_sequential"] = _h_entry("NOT_TESTABLE", reason="sequential_oc missing required p_true grid or methods.")
    else:
        H["H11_sequential"] = _h_entry("NOT_EXECUTED", reason="sequential_oc table missing.")

    # H12 extra targets
    at = T.get("audit_targets", pd.DataFrame())
    if len(at):
        g = at[(at.estimator == "ppi_pp") & (at.n >= 100)]
        if len(g):
            thr_cov = nom - COV_TOL
            prereg_ok = bool((g.coverage_hi >= thr_cov).all())
            point_ok = bool((g.coverage >= thr_cov).all())
            strict_pass = bool((g.coverage_lo >= thr_cov).all()) if "coverage_lo" in g else point_ok
            strict_fail = bool((g.coverage_hi < thr_cov).any())
            st, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
                prereg_ok, point_ok, strict_pass, strict_fail,
                "Secondary-target PPI++ coverage CI straddles nominal - 2pp.",
            )
            H["H12_targets"] = _h_entry(
                st, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
                ci_straddles_threshold=strad, reason=rsn,
                min_coverage=float(g.coverage.min()), targets=sorted(g.target.unique().tolist()),
            )
        else:
            H["H12_targets"] = _h_entry("NOT_TESTABLE", reason="No audit_targets rows with n >= 100.")
    else:
        H["H12_targets"] = _h_entry("NOT_EXECUTED", reason="audit_targets table missing.")

    # H13, H14, H15, H17 (ESS law & verifiable domains)
    law = T.get("ess_law", pd.DataFrame())
    if len(law):
        med_err = float(law.pilot_abs_rel_err_median.median())
        ok = bool(med_err <= 0.10)
        H["H13_pilot_law"] = _h_entry(
            "PASS" if ok else "FAIL",
            preregistered_verdict="PASS" if ok else "FAIL",
            point_estimate_status="SUPPORTS" if ok else "CONTRADICTS",
            strict_ci_status="CONFIRMED" if ok else "REFUTED",
            ci_straddles_threshold=False,
            median_abs_rel_err=med_err, p90_abs_rel_err=float(law.pilot_abs_rel_err_median.quantile(0.9)),
            full_rho_median_abs_rel_err=float(law.full_rho_abs_rel_err.median()),
            n_combos=int(len(law)), n_pilot=int(cfg["verifiable"]["n_pilot"]),
        )
        ceil = T.get("_ceiling", {})
        hs = law[(law.domain == "helpsteer2") & (law.target == "helpfulness_le1")]
        if ceil.get("available") and len(hs):
            rmax = ceil["binary"]["rho_max"]
            best_rho = float(hs.rho.max())
            ok = bool(best_rho <= rmax * 1.05 and best_rho / rmax >= 0.7)
            H["H14_ceiling"] = _h_entry(
                "PASS" if ok else "FAIL",
                preregistered_verdict="PASS" if ok else "FAIL",
                point_estimate_status="SUPPORTS" if ok else "CONTRADICTS",
                strict_ci_status="CONFIRMED" if ok else "REFUTED",
                ci_straddles_threshold=False,
                rho_max_binary=rmax, ess_max_binary=ceil["binary"]["ess_max"],
                best_judge_rho=best_rho, best_rho_over_max=float(best_rho / rmax),
                r1_single_annotator=ceil["binary"]["r1_single_annotator"],
            )
        else:
            H["H14_ceiling"] = _h_entry(
                "NOT_TESTABLE", reason="Per-annotator HelpSteer2 disagreement data unavailable (e.g. synthetic data)."
            )

        # Match both legacy 'verifiable' label and v4 domain labels ('math', 'trivia', 'code')
        vv = law[law.domain.isin(["verifiable", "math", "trivia", "code"])]
        weak = cfg["primary"]["judge"]
        strong = [j["name"] for j in cfg["judges"] if j.get("role") == "strong"]
        if len(vv) and len(hs) and strong:
            def best(dfr, names):
                d = dfr[dfr.judge.isin(names)]
                return d.loc[d.ess_observed.idxmax()] if len(d) else None
            sv, wv = best(vv, strong), best(vv, [weak])
            sh, wh = best(hs, strong), best(hs, [weak])
            if all(x is not None for x in (sv, wv, sh, wh)):
                d_v = float(sv.ess_observed_lo - wv.ess_observed_hi)
                d_h = float(sh.ess_observed_hi - wh.ess_observed_lo)
                d_v_pt = float(sv.ess_observed - wv.ess_observed)
                d_h_pt = float(sh.ess_observed - wh.ess_observed)
                prereg_ok = bool(d_v > d_h)
                point_ok = bool(d_v_pt > d_h_pt)
                strict_fail = bool(float(sv.ess_observed_hi - wv.ess_observed_lo) <= float(sh.ess_observed_lo - wh.ess_observed_hi))
                st, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
                    prereg_ok, point_ok, prereg_ok, strict_fail,
                    "Strong-vs-weak verifiable vs subjective ESS difference CIs overlap.",
                )
                H["H15_interaction"] = _h_entry(
                    st, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
                    ci_straddles_threshold=strad, reason=rsn,
                    verifiable_strong_minus_weak_lower=d_v, helpsteer_strong_minus_weak_upper=d_h,
                    verifiable_strong_ess=float(sv.ess_observed), verifiable_weak_ess=float(wv.ess_observed),
                    helpsteer_strong_ess=float(sh.ess_observed), helpsteer_weak_ess=float(wh.ess_observed),
                )
            else:
                H["H15_interaction"] = _h_entry("NOT_TESTABLE", reason="Missing strong or weak judge in verifiable/HelpSteer2.")
        else:
            H["H15_interaction"] = _h_entry(
                "NOT_EXECUTED" if not len(vv) else "NOT_TESTABLE",
                reason="Verifiable domain or strong-role judge absent from ess_law.",
            )

        if len(vv):
            b = vv.loc[vv.ess_observed.idxmax()]
            prereg_ok = bool(b.ess_observed_lo >= 2.0)
            point_ok = bool(b.ess_observed >= 2.0)
            strict_fail = bool(b.ess_observed_hi < 2.0)
            st, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
                prereg_ok, point_ok, prereg_ok, strict_fail,
                f"Best verifiable ESS CI [{b.ess_observed_lo:.2f}, {b.ess_observed_hi:.2f}] straddles 2.0.",
            )
            H["H17_reliable_labels"] = _h_entry(
                st, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
                ci_straddles_threshold=strad, reason=rsn,
                best_judge=str(b.judge), best_domain=str(b.domain),
                ess=float(b.ess_observed), ess_lo=float(b.ess_observed_lo),
                ess_hi=float(b.ess_observed_hi), rho=float(b.rho),
            )
        else:
            H["H17_reliable_labels"] = _h_entry("NOT_EXECUTED", reason="No verifiable domain rows in ess_law.")
    else:
        for k in ("H13_pilot_law", "H14_ceiling", "H15_interaction", "H17_reliable_labels"):
            H[k] = _h_entry("NOT_EXECUTED", reason="ess_law table missing.")

    # H18-H23 (v4 Dorner map)
    dc = T.get("dorner_cells", pd.DataFrame())
    if len(dc):
        ok = dc[dc.tau_soft_lo.notna()] if "tau_soft_lo" in dc else dc
        ok_verif = ok[ok.domain != "subjective"]
        subj = ok[ok.domain == "subjective"]

        # H18: verifiable cells only (subjective excluded; evaluate violation share on in-domain cells where bound_soft is defined)
        if len(ok_verif):
            in_dom = ok_verif[ok_verif.bound_soft.notna()]
            if len(in_dom):
                viol = float((in_dom.tau_soft_lo > in_dom.bound_soft).mean())
                passed = bool(viol <= 0.05)
                H["H18_bound_holds"] = _h_entry(
                    "PASS" if passed else "FAIL",
                    preregistered_verdict="PASS" if passed else "FAIL",
                    point_estimate_status="SUPPORTS" if passed else "CONTRADICTS",
                    strict_ci_status="CONFIRMED" if passed else "REFUTED",
                    ci_straddles_threshold=False,
                    share_cells_violating=viol, n_cells=int(len(ok_verif)), n_cells_in_domain=int(len(in_dom)),
                )
            else:
                H["H18_bound_holds"] = _h_entry(
                    "NOT_TESTABLE", reason="No verifiable cells fell inside the Dorner bound domain (eps_soft <= 2*b).",
                    n_cells=int(len(ok_verif)), n_cells_in_domain=0,
                )
        else:
            H["H18_bound_holds"] = _h_entry("NOT_EXECUTED", reason="No verifiable cells in dorner_cells.")

        # H19: verifiable cells only
        if len(ok_verif):
            weak_c = ok_verif[ok_verif.eps_soft >= 1]
            strong_c = ok_verif[ok_verif.eps_soft < 0.5]
            if len(strong_c):
                passed = bool((len(weak_c) == 0 or not (weak_c.tau_soft_lo > 2).any()) and (strong_c.tau_soft_lo > 2).any())
                H["H19_asymmetry_decides"] = _h_entry(
                    "PASS" if passed else "FAIL",
                    preregistered_verdict="PASS" if passed else "FAIL",
                    point_estimate_status="SUPPORTS" if passed else "CONTRADICTS",
                    strict_ci_status="CONFIRMED" if passed else "REFUTED",
                    ci_straddles_threshold=False,
                    cells_eps_ge_1=int(len(weak_c)),
                    cells_eps_ge_1_beating_two=int((weak_c.tau_soft_lo > 2).sum()) if len(weak_c) else 0,
                    cells_eps_lt_half=int(len(strong_c)),
                    cells_eps_lt_half_beating_two=int((strong_c.tau_soft_lo > 2).sum()),
                )
            else:
                H["H19_asymmetry_decides"] = _h_entry(
                    "NOT_TESTABLE", reason="No verifiable cells achieved eps_soft < 0.5.",
                    cells_eps_ge_1=int(len(weak_c)), cells_eps_lt_half=0,
                )
        else:
            H["H19_asymmetry_decides"] = _h_entry("NOT_EXECUTED", reason="No verifiable cells in dorner_cells.")

        # H20: math easier than code
        med = ok_verif.groupby("domain").eps_soft.median() if len(ok_verif) else pd.Series(dtype=float)
        if {"math", "code"}.issubset(med.index):
            passed = bool(med["math"] < med["code"])
            H["H20_math_easier_than_code"] = _h_entry(
                "PASS" if passed else "FAIL",
                preregistered_verdict="PASS" if passed else "FAIL",
                point_estimate_status="SUPPORTS" if passed else "CONTRADICTS",
                strict_ci_status="CONFIRMED" if passed else "REFUTED",
                ci_straddles_threshold=False,
                **{f"median_eps_{k}": float(x) for k, x in med.items()},
            )
        else:
            H["H20_math_easier_than_code"] = _h_entry(
                "NOT_EXECUTED", reason="Both math and code verifiable domains are required for H20."
            )

        # H21: reasoning helps verification (symmetric missing-domain check — never default missing code to 1.0)
        th = [j["name"] for j in cfg["judges"] if j.get("reasoning")]
        base_twins = {j["name"]: j.get("reasoning_twin") for j in cfg["judges"] if j.get("reasoning_twin")}
        pairs_list = []
        for r_name, twin in base_twins.items():
            a_ = ok_verif[ok_verif.judge == r_name].set_index(["domain", "generator"]).eps_soft
            b_ = ok_verif[ok_verif.judge == twin].set_index(["domain", "generator"]).eps_soft
            jn = pd.concat([a_.rename("r"), b_.rename("b")], axis=1).dropna()
            if len(jn):
                pairs_list.append(jn.assign(pair=r_name))
        if pairs_list:
            pairs_df = pd.concat(pairs_list).reset_index()
            red = (pairs_df.r < pairs_df.b).groupby(pairs_df.domain).mean()
            if {"math", "code"}.issubset(red.index):
                passed = bool(red["math"] >= 0.75 and red["code"] >= 0.50)
                H["H21_reasoning_helps_verification"] = _h_entry(
                    "PASS" if passed else "FAIL",
                    preregistered_verdict="PASS" if passed else "FAIL",
                    point_estimate_status="SUPPORTS" if passed else "CONTRADICTS",
                    strict_ci_status="CONFIRMED" if passed else "REFUTED",
                    ci_straddles_threshold=False,
                    **{f"share_cells_eps_reduced_{k}": float(x) for k, x in red.items()},
                    reasoning_judges=th,
                )
            else:
                H["H21_reasoning_helps_verification"] = _h_entry(
                    "NOT_TESTABLE",
                    reason=f"Reasoning twin pairs missing math or code domain (present: {sorted(red.index.tolist())}).",
                    **{f"share_cells_eps_reduced_{k}": float(x) for k, x in red.items()},
                    reasoning_judges=th,
                )
        else:
            H["H21_reasoning_helps_verification"] = _h_entry(
                "NOT_EXECUTED", reason="No reasoning/non-reasoning twin pairs present in dorner_cells."
            )

        # H22: self-audit penalty
        rg = T.get("dorner_regression", pd.DataFrame())
        if len(rg) and "self_audit" in set(rg.term):
            from scipy import stats as sps

            r_ = rg.set_index("term").loc["self_audit"]
            coef, se = float(r_.coef), float(r_.se_hc1)
            df_t = int(r_.df_t) if "df_t" in r_.index else max(int(r_.n_cells) - len(rg), 1)
            t_mult = float(sps.t.ppf(0.975, df=max(df_t, 1)))
            ci_hi = coef + t_mult * se
            ci_lo = coef - t_mult * se
            prereg_ok = bool(coef < 0 and ci_hi < 0)
            point_ok = bool(coef < 0)
            strict_fail = bool(ci_lo >= 0)
            st, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
                prereg_ok, point_ok, prereg_ok, strict_fail,
                f"self_audit 95% Student-t CI [{ci_lo:.3f}, {ci_hi:.3f}] (df={df_t}) straddles 0.",
            )
            extra_h22 = {"coef_log_tau": coef, "se": se, "ci_95": [ci_lo, ci_hi], "df_t": df_t}
            if "se_twoway" in r_.index and np.isfinite(float(r_.se_twoway)):
                extra_h22["se_twoway"] = float(r_.se_twoway)
            H["H22_self_audit_penalty"] = _h_entry(
                st, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
                ci_straddles_threshold=strad, reason=rsn,
                **extra_h22,
            )
        else:
            H["H22_self_audit_penalty"] = _h_entry(
                "NOT_TESTABLE", reason="self_audit term not estimable in dorner_regression."
            )

        # H23: subjective ratings stay below 2x
        if len(subj):
            prereg_ok = bool((subj.tau_soft_hi < 2.0).all())
            point_ok = bool((subj.tau_soft < 2.0).all())
            strict_fail = bool((subj.tau_soft_lo >= 2.0).any())
            st, prereg, pt_st, ci_st, strad, rsn = _eval_with_ci(
                prereg_ok, point_ok, prereg_ok, strict_fail,
                "At least one subjective judge tau_soft CI straddles 2.0.",
            )
            H["H23_subjective_below_two"] = _h_entry(
                st, preregistered_verdict=prereg, point_estimate_status=pt_st, strict_ci_status=ci_st,
                ci_straddles_threshold=strad, reason=rsn,
                max_tau_soft=float(subj.tau_soft.max()),
                max_tau_soft_hi=float(subj.tau_soft_hi.max()),
                best_judge=str(subj.loc[subj.tau_soft.idxmax(), "judge"]),
            )
        else:
            H["H23_subjective_below_two"] = _h_entry("NOT_EXECUTED", reason="No subjective cells in dorner_cells.")
    else:
        for k in ("H18_bound_holds", "H19_asymmetry_decides", "H20_math_easier_than_code",
                  "H21_reasoning_helps_verification", "H22_self_audit_penalty", "H23_subjective_below_two"):
            H[k] = _h_entry("NOT_EXECUTED", reason="dorner_cells table missing (verifiable v4 stage not executed).")

    # Return in canonical H1..H23 order so no hypothesis is ever silently dropped
    return {k: H[k] for k in CANONICAL_HYPOTHESES}


def _figures(cfg, root: Path, T):
    fig_dir = root / "figures"
    pj, pp = cfg["primary"]["judge"], cfg["primary"]["protocol"]
    s = T["audit_summary"]
    if len(s):
        s = s[(s.judge == pj) & (s.protocol == pp)]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        for est, g in s.groupby("estimator"):
            ax[0].plot(g.n, g.coverage, marker="o", label=est)
            ax[1].plot(g.n, g.mean_width, marker="o", label=est)
        ax[0].axhline(1 - cfg["audit"]["alpha"], ls="--", c="k", lw=0.8)
        ax[0].set(xscale="log", xlabel="human audits n", ylabel="CI coverage", ylim=(0, 1.02))
        ax[1].set(xscale="log", yscale="log", xlabel="human audits n", ylabel="mean CI width")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"audit_coverage_width.{ext}")
        plt.close(fig)
    oc = T["certification_oc"]
    if len(oc):
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        for m, g in oc.groupby("method"):
            ax.plot(g.p_true, g.p_accept, marker="o", label=m)
        ax.axvline(cfg["certification"]["tau"], ls="--", c="k", lw=0.8)
        ax.set(xlabel="true batch defect rate", ylabel="P(accept)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"certification_oc.{ext}")
        plt.close(fig)
    dc = T["dorner_cells"]
    if len(dc):
        fig, ax = plt.subplots(figsize=(5.6, 4.3))
        mk = {"math": "o", "trivia": "s", "code": "^", "subjective": "x"}
        for dom, g in dc.groupby("domain"):
            ax.scatter(1 / g.eps_soft.clip(lower=1e-3), g.tau_soft, marker=mk.get(dom, "o"), label=dom, alpha=.8)
        xs = np.linspace(0.3, max(2.0, float((1 / dc.eps_soft.clip(lower=1e-3)).max()) * 1.05), 200)
        ax.plot(xs, 2 * xs, "k--", lw=.8, label="Dorner bound 2/eps")
        ax.axhline(2, color="grey", ls=":", lw=1, label="twice the data")
        ax.set(xscale="log", yscale="log", xlabel="1/eps  (generator errors per judge error)",
               ylabel="sample-efficiency factor tau (soft)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"dorner_map.{ext}")
        plt.close(fig)
        for dom, g in dc.groupby("domain"):
            pv = g.pivot_table(index="judge", columns="generator", values="tau_soft")
            fig, ax = plt.subplots(figsize=(1.2 + .9 * pv.shape[1], 1 + .45 * pv.shape[0]))
            im = ax.imshow(pv.values, cmap="viridis", aspect="auto")
            ax.set_xticks(range(pv.shape[1]), pv.columns, rotation=40, ha="right", fontsize=7)
            ax.set_yticks(range(pv.shape[0]), pv.index, fontsize=7)
            for i_ in range(pv.shape[0]):
                for j_ in range(pv.shape[1]):
                    if np.isfinite(pv.values[i_, j_]):
                        ax.text(j_, i_, f"{pv.values[i_, j_]:.1f}", ha="center", va="center", color="w", fontsize=6)
            ax.set_title(f"{dom}: tau (judge x generator)", fontsize=8)
            fig.colorbar(im, ax=ax, shrink=.7)
            fig.tight_layout()
            for ext in ("pdf", "png"):
                fig.savefig(fig_dir / f"grid_{dom}.{ext}")
            plt.close(fig)
    lw = T["ess_law"]
    if len(lw):
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        for dom, g in lw.groupby("domain"):
            ax.errorbar(g.pilot_pred_median, g.ess_observed,
                        xerr=[g.pilot_pred_median - g.pilot_pred_p10, g.pilot_pred_p90 - g.pilot_pred_median],
                        fmt="o", ms=4, capsize=2, label=dom)
        hi = max(lw.ess_observed.max(), lw.pilot_pred_p90.max()) * 1.05
        ax.plot([1, hi], [1, hi], "k--", lw=0.8)
        ceil = T.get("_ceiling", {})
        if ceil.get("available"):
            ax.axhline(ceil["binary"]["ess_max"], color="grey", ls=":", lw=1, label="HelpSteer2 label-reliability ceiling")
        ax.set(xlabel="predicted multiplier from a 100-label pilot", ylabel="realised audit multiplier (ESS)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"ess_law.{ext}")
        plt.close(fig)
    sq = T["sequential_oc"]
    if len(sq):
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        for m, g in sq.groupby("method"):
            ax[0].plot(g.p_true, g.p_certify, marker="o", label=m)
            ax[1].plot(g.p_true, g.mean_audits, marker="o", label=m)
        for x in ax:
            x.axvline(cfg["certification"]["tau"], ls="--", c="k", lw=0.8)
        ax[0].set(xlabel="true batch defect rate", ylabel="P(certified)")
        ax[1].set(xlabel="true batch defect rate", ylabel="mean audits to decision")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"sequential.{ext}")
        plt.close(fig)
    mp = T["manipulation_population"]
    if len(mp):
        g = mp[mp.judge == pj]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        for (est, sp), h in g.groupby(["estimator", "spotlight"]):
            lab = f"{est}{' +spot' if sp else ''}"
            ax[0].plot(h.rho, h.bias, marker="o", label=lab)
            ax[1].plot(h.rho, h.coverage, marker="o", label=lab)
        ax[0].set(xlabel="fraction of defects carrying an injection", ylabel="bias of defect-rate estimate")
        ax[1].axhline(1 - cfg["audit"]["alpha"], ls="--", c="k", lw=0.8)
        ax[1].set(xlabel="fraction of defects carrying an injection", ylabel="CI coverage", ylim=(0, 1.02))
        ax[1].legend(fontsize=6)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"manipulation.{ext}")
        plt.close(fig)


def _fmt(x, nd=3):
    try:
        v = float(x)
        return f"{v:.{nd}f}" if np.isfinite(v) else "[TBD]"
    except (TypeError, ValueError):
        return "[TBD]"


def _macros(cfg, H, T, info) -> str:
    pj = cfg["primary"]["judge"]
    jv = T["judge_validation"]
    row = jv[(jv.judge == pj) & (jv.protocol == cfg["primary"]["protocol"]) & (jv.spotlight == False)] if len(jv) else pd.DataFrame()  # noqa: E712
    r = row.iloc[0] if len(row) else {}
    h2 = H.get("H2_efficiency", {})
    h13 = H.get("H13_pilot_law", {})
    m = {
        "RunProfile": cfg["run_name"], "NItems": info.get("n_items", "[TBD]"),
        "DefectRate": _fmt(info.get("defect_rate")), "PrimaryJudge": pj,
        "PrimaryAUROC": _fmt(r.get("auroc") if len(row) else None), "PrimaryQWK": _fmt(r.get("qwk") if len(row) else None),
        "PPICovMin": _fmt(H.get("H1_validity", {}).get("ppi_pp_min_coverage")),
        "JudgeOnlyCov": _fmt(H.get("H1_validity", {}).get("judge_only_mean_coverage")),
        "ESSRatio": _fmt(h2.get("ess_ratio"), 2),
        "AuditSavings": _fmt(100 * h2["audit_savings"], 1) if "audit_savings" in h2 else "[TBD]",
        "StratESSRatio": _fmt(H.get("H3_stratified", {}).get("strat_ess_ratio"), 2),
        "ManipShift": _fmt(H.get("H4_manipulation_validity", {}).get("judge_only_downward_shift")),
        "ManipPPICov": _fmt(H.get("H4_manipulation_validity", {}).get("ppi_pp_coverage_at_max_rho")),
        "EvasionNoSpot": _fmt(H.get("H5_spotlighting", {}).get("evasion_no_spotlight")),
        "EvasionSpot": _fmt(H.get("H5_spotlighting", {}).get("evasion_spotlight")),
        "CertTypeOne": _fmt(H.get("H6_certification", {}).get("ppi_pp_type1_max")),
        "CertPowerPPI": _fmt(H.get("H6_certification", {}).get("ppi_pp_power")),
        "CertPowerClassical": _fmt(H.get("H6_certification", {}).get("classical_wilson_power")),
        "MetaAuditAUROC": _fmt(H.get("H7_meta_audit", {}).get("auroc_ds")),
        "EnsESS": _fmt(H.get("H9_ensemble", {}).get("xppi_ens_ess"), 2),
        "ActiveESS": _fmt(H.get("H10_active", {}).get("active_ess"), 2),
        "SeqAuditsPPI": _fmt(H.get("H11_sequential", {}).get("ppi_mean_audits"), 0),
        "SeqAuditsClassical": _fmt(H.get("H11_sequential", {}).get("classical_mean_audits"), 0),
        "LawErr": _fmt(100 * h13["median_abs_rel_err"], 1) if "median_abs_rel_err" in h13 else "[TBD]",
        "RhoMax": _fmt(H.get("H14_ceiling", {}).get("rho_max_binary")),
        "ESSMax": _fmt(H.get("H14_ceiling", {}).get("ess_max_binary"), 2),
        "BestRhoRatio": _fmt(H.get("H14_ceiling", {}).get("best_rho_over_max"), 2),
        "VerifESS": _fmt(H.get("H17_reliable_labels", {}).get("ess"), 2),
        "VerifStrongESS": _fmt(H.get("H15_interaction", {}).get("verifiable_strong_ess"), 2),
        "VerifWeakESS": _fmt(H.get("H15_interaction", {}).get("verifiable_weak_ess"), 2),
        "HSStrongESS": _fmt(H.get("H15_interaction", {}).get("helpsteer_strong_ess"), 2),
        "HSWeakESS": _fmt(H.get("H15_interaction", {}).get("helpsteer_weak_ess"), 2),
        "CertECTypeOne": _fmt(H.get("H16_corrected_certificate", {}).get("ppi_pp_ec_type1_max")),
        "NCells": H.get("H18_bound_holds", {}).get("n_cells", "[TBD]"),
        "ShareViolating": _fmt(H.get("H18_bound_holds", {}).get("share_cells_violating")),
        "MedEpsMath": _fmt(H.get("H20_math_easier_than_code", {}).get("median_eps_math")),
        "MedEpsCode": _fmt(H.get("H20_math_easier_than_code", {}).get("median_eps_code")),
        "MedEpsTrivia": _fmt(H.get("H20_math_easier_than_code", {}).get("median_eps_trivia")),
        "SelfCoef": _fmt(H.get("H22_self_audit_penalty", {}).get("coef_log_tau")),
    }
    words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    for k, v in H.items():   # TeX command names cannot contain digits: H1 -> \VerdictHone
        num = k.split("_")[0][1:]
        m["VerdictH" + "".join(words[int(ch)] for ch in num)] = v["verdict"]
        if num == "10":
            m["VerdictHten"] = v["verdict"]
    lines = [f"\\newcommand{{\\{k}}}{{{str(v).replace('_', chr(92) + '_')}}}" for k, v in m.items()]
    return "% auto-generated by metaaudit.report -- do not edit\n" + "\n".join(lines) + "\n"


def build_report(cfg: dict, root: Path, items: pd.DataFrame, jd: pd.DataFrame) -> dict:
    names = ["judge_validation", "audit_summary", "audit_n_needed", "certification_oc", "certification_summary",
             "manipulation_items", "manipulation_by_payload", "manipulation_population", "rca_slices", "meta_audit",
             "mtbench_validation", "mtbench_ppi", "audit_targets", "audit_cost", "ess_theory", "sequential_oc", "ess_law",
             "verifiable_validation", "certification_summary_verifiable", "dorner_cells", "asymmetry",
             "dorner_regression", "breakeven", "ensemble_verifiable", "generation_summary"]
    T = {n: _read(root, n) for n in names}
    cp = root / "tables" / "reliability_ceiling.json"
    T["_ceiling"] = json.loads(cp.read_text()) if cp.exists() else {}
    info = json.loads((root / "stages" / "data.done").read_text())
    judge_info = json.loads((root / "stages" / "judge.done").read_text())
    H = hypotheses(cfg, T)
    mock = any(str(j.get("model", "")).startswith("mock") for j in cfg["judges"]) or cfg["data"]["source"] == "synthetic"
    findings = {"run": cfg["run_name"], "mock_or_synthetic": mock, "data": info, "judge": judge_info,
                "primary": cfg["primary"], "hypotheses": H}
    (root / "findings.json").write_text(json.dumps(findings, indent=2, default=float))
    _figures(cfg, root, T)
    (root / "macros.tex").write_text(_macros(cfg, H, T, info))
    write_tables(str(root / "metaaudit.sqlite"),
                 {"items": items.drop(columns=[c for c in items.columns if c in ("prompt", "response")]),
                  "judgments": jd, **{k: v for k, v in T.items() if not k.startswith("_")}})
    warn = ("> **WARNING: mock judge / synthetic data. These numbers are meaningless and must never be "
            "reported.**\n\n" if mock else "")
    md = [f"# MetaAudit final report — {cfg['run_name']}\n", warn,
          f"Items: {info['n_items']} (defect rate {info['defect_rate']:.3f}); primary analysis: "
          f"{cfg['primary']['judge']} / {cfg['primary']['protocol']}.\n", "## Pre-registered hypotheses\n",
          "| Hypothesis | Status | Prereg | Key numbers |", "|---|---|---|---|"]
    skip_keys = {"verdict", "status", "preregistered_verdict", "point_estimate_status",
                 "strict_ci_status", "ci_straddles_threshold"}
    for k, v in H.items():
        nums = ", ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}"
                         for a, b in v.items() if a not in skip_keys and b != "")
        md.append(f"| {k} | {v['status']} | {v['preregistered_verdict']} | {nums} |")
    for n in ["dorner_cells", "asymmetry", "dorner_regression", "breakeven", "ensemble_verifiable", "generation_summary",
              "ess_law", "verifiable_validation", "certification_summary_verifiable", "judge_validation", "audit_cost",
              "ess_theory", "certification_summary", "sequential_oc", "manipulation_items", "mtbench_validation"]:
        if len(T[n]):
            md += [f"\n## {n}\n", T[n].round(4).to_markdown(index=False) if _has_tabulate() else T[n].round(4).to_csv(index=False)]
    (root / "FINAL_REPORT.md").write_text("\n".join(md))
    facts = ["# Résumé facts (copy only PASS-supported, non-mock numbers; always quote n and CI)\n", warn]
    for k, v in H.items():
        facts.append(f"- {k}: {v['status']} (prereg={v['preregistered_verdict']}) — "
                     + json.dumps({a: b for a, b in v.items() if a not in ("verdict", "status")}, default=float))
    (root / "RESUME_FACTS.md").write_text("\n".join(facts))
    return findings


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
