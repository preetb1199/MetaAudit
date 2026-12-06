"""Tests for the explicit 5-state hypothesis registry (H1-H23) in metaaudit.report."""
from __future__ import annotations

import pandas as pd

from metaaudit.report import CANONICAL_HYPOTHESES, hypotheses


def _base_cfg():
    return {
        "audit": {"alpha": 0.1},
        "primary": {"judge": "j-weak", "protocol": "rubric"},
        "certification": {"tau": 0.15},
        "verifiable": {"n_pilot": 100},
        "judges": [
            {"name": "j-weak", "model": "m-weak"},
            {"name": "j-strong", "model": "m-strong", "role": "strong", "reasoning": True, "reasoning_twin": "j-weak"},
        ],
    }


def _empty_tables():
    names = [
        "audit_summary", "manipulation_population", "manipulation_items", "certification_summary",
        "meta_audit", "mtbench_ppi", "sequential_oc", "audit_targets", "ess_law",
        "dorner_cells", "dorner_regression",
    ]
    t = {n: pd.DataFrame() for n in names}
    t["_ceiling"] = {}
    return t


def test_all_23_hypotheses_always_emitted_as_not_executed_when_empty():
    H = hypotheses(_base_cfg(), _empty_tables())
    assert list(H.keys()) == CANONICAL_HYPOTHESES
    for k, v in H.items():
        assert v["status"] == "NOT_EXECUTED", k
        assert v["verdict"] == "NOT_EXECUTED", k
        assert v["preregistered_verdict"] == "N/A", k
        assert "reason" in v and len(v["reason"]) > 0


def test_inconclusive_state_when_ci_straddles_threshold():
    T = _empty_tables()
    # H2: ESS_MIN = 1.33. Point estimate = 1.40 >= 1.33, CI = [1.20, 1.60] straddles 1.33 -> INCONCLUSIVE!
    T["audit_summary"] = pd.DataFrame([
        {"judge": "j-weak", "protocol": "rubric", "n": 200, "estimator": "ppi_pp",
         "coverage": 0.90, "coverage_lo": 0.885, "coverage_hi": 0.915,
         "ess_ratio": 1.40, "ess_lo": 1.20, "ess_hi": 1.60, "audit_savings": 0.285},
        {"judge": "j-weak", "protocol": "rubric", "n": 200, "estimator": "judge_only",
         "coverage": 0.05, "coverage_lo": 0.03, "coverage_hi": 0.07,
         "ess_ratio": 1.0, "ess_lo": 1.0, "ess_hi": 1.0, "audit_savings": 0.0},
    ])
    H = hypotheses(_base_cfg(), T)
    assert H["H1_validity"]["status"] == "PASS"
    assert H["H2_efficiency"]["status"] == "INCONCLUSIVE"
    assert H["H2_efficiency"]["preregistered_verdict"] == "PASS"
    assert H["H2_efficiency"]["point_estimate_status"] == "SUPPORTS"
    assert H["H2_efficiency"]["ci_straddles_threshold"] is True


def test_h15_h17_match_v4_domains_h18_h19_exclude_subjective_and_h21_requires_code():
    T = _empty_tables()
    # ess_law uses v4 domain name 'math' (NOT 'verifiable')
    T["ess_law"] = pd.DataFrame([
        {"domain": "helpsteer2", "target": "helpfulness_le1", "judge": "j-weak",
         "rho": 0.40, "ess_observed": 1.20, "ess_observed_lo": 1.15, "ess_observed_hi": 1.25,
         "pilot_abs_rel_err_median": 0.05, "full_rho_abs_rel_err": 0.02},
        {"domain": "helpsteer2", "target": "helpfulness_le1", "judge": "j-strong",
         "rho": 0.45, "ess_observed": 1.25, "ess_observed_lo": 1.20, "ess_observed_hi": 1.30,
         "pilot_abs_rel_err_median": 0.05, "full_rho_abs_rel_err": 0.02},
        {"domain": "math", "target": "wrong@g1", "judge": "j-weak",
         "rho": 0.50, "ess_observed": 1.33, "ess_observed_lo": 1.25, "ess_observed_hi": 1.40,
         "pilot_abs_rel_err_median": 0.06, "full_rho_abs_rel_err": 0.03},
        {"domain": "math", "target": "wrong@g1", "judge": "j-strong",
         "rho": 0.85, "ess_observed": 3.60, "ess_observed_lo": 3.20, "ess_observed_hi": 4.00,
         "pilot_abs_rel_err_median": 0.07, "full_rho_abs_rel_err": 0.04},
    ])
    # dorner_cells has math + subjective (NO code!)
    T["dorner_cells"] = pd.DataFrame([
        {"domain": "math", "generator": "g1", "judge": "j-weak",
         "eps_soft": 1.1, "tau_soft": 1.4, "tau_soft_lo": 1.2, "tau_soft_hi": 1.6, "bound_soft": 1.8},
        {"domain": "math", "generator": "g1", "judge": "j-strong",
         "eps_soft": 0.3, "tau_soft": 4.0, "tau_soft_lo": 3.5, "tau_soft_hi": 4.5, "bound_soft": 6.67},
        # Subjective cell intentionally violating bound to prove H18 excludes subjective!
        {"domain": "subjective", "generator": "helpsteer2", "judge": "j-weak",
         "eps_soft": 0.9, "tau_soft": 1.5, "tau_soft_lo": 1.4, "tau_soft_hi": 1.6, "bound_soft": 1.1},
    ])
    H = hypotheses(_base_cfg(), T)
    assert H["H15_interaction"]["status"] == "PASS"
    assert H["H17_reliable_labels"]["status"] == "PASS"
    # H18 must PASS (only verifiable math cells checked; subjective excluded)
    assert H["H18_bound_holds"]["status"] == "PASS"
    assert H["H18_bound_holds"]["n_cells"] == 2
    assert H["H19_asymmetry_decides"]["status"] == "PASS"
    # H20 and H21 MUST NOT silently pass when 'code' domain is missing!
    assert H["H20_math_easier_than_code"]["status"] == "NOT_EXECUTED"
    assert H["H21_reasoning_helps_verification"]["status"] == "NOT_TESTABLE"
    assert H["H23_subjective_below_two"]["status"] == "PASS"
