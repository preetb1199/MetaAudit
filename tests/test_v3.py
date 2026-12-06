import numpy as np
import pandas as pd

from metaaudit.analysis import certification, law
from metaaudit.data.verifiable import extract_pred, gsm8k_gold, is_equiv, last_boxed
from metaaudit.judges.client import MockGenerator, ResponseCache
from metaaudit.judges.prompts import solve_messages, verify_messages
from metaaudit.judges.runner import build_jobs


def test_checker_cases():
    assert last_boxed(r"x \boxed{\frac{1}{2}} y") == r"\frac{1}{2}"
    for pred, gold, ok in [(r"\boxed{\dfrac{1}{2}}", r"\frac12", True), (r"\boxed{0.5}", r"\frac{1}{2}", True),
                           (r"\boxed{x=5}", "5", True), (r"\boxed{1,000}", "1000", True), (r"\boxed{7}", "8", False),
                           (r"\boxed{90^\circ}", "90", True), (r"\boxed{\$18.00}", "18", True),
                           ("The answer is 42.", "42", True), (r"\boxed{-\frac{3}{4}}", "-0.75", True)]:
        assert is_equiv(extract_pred(pred), gold) is ok, (pred, gold)
    assert gsm8k_gold("work\n#### 1,234") == "1234"
    assert not is_equiv(None, "3")


def test_verify_prompt_hides_gold():
    m = verify_messages("What is 2+2?", r"\boxed{4}")
    assert "gold" not in m[1]["content"].lower() and "4" in m[1]["content"]
    assert "boxed" in solve_messages("q")[1]["content"]


def test_mock_generator_and_label(tmp_path):
    g = MockGenerator({"name": "g", "model": "mock", "p_correct": 0.6}, ResponseCache(str(tmp_path / "c.sqlite")))
    outs = [g.complete(solve_messages(f"q{i}"), {"gold": "10"})["text"] for i in range(300)]
    acc = np.mean([is_equiv(extract_pred(t), "10") for t in outs])
    assert 0.5 < acc < 0.7


def test_per_judge_flags():
    items = pd.DataFrame({"item_id": ["a"], "prompt": ["p"], "response": ["r"], "y_score": [1], "y": [1]})
    v = pd.DataFrame({"item_id": ["vf-1"], "domain": ["math"], "problem": ["2+2"], "response": [r"\boxed{4}"], "y": [0]})
    cfg = {"judges": [{"name": "w"}, {"name": "s", "protocols": ["rubric"], "mtbench": False, "manipulation": False},
                      {"name": "hs_off", "helpsteer2": False}],
           "protocols": ["direct", "rubric"], "manipulation": {"enabled": False, "spotlight": [False]},
           "mtbench": {"enabled": False}}
    jobs = build_jobs(cfg, items, None, None, v)
    by = {}
    for j in jobs:
        by.setdefault(j.judge, set()).add(j.protocol)
    assert by["w"] == {"direct", "rubric", "verify"} and by["s"] == {"rubric", "verify"} and by["hs_off"] == {"verify"}


def test_law_prediction_accurate_on_synthetic():
    rng = np.random.default_rng(0)
    N = 6000
    y = (rng.random(N) < 0.2).astype(float)
    f = 1 / (1 + np.exp(-(np.where(y == 1, 1.5, -1.5) + rng.normal(0, 1.0, N))))
    cfg = {"verifiable": {"law_n": 400, "law_reps": 300, "n_pilot": 100, "pilot_draws": 100}, "audit": {"alpha": 0.1}}
    t = law.law_table([{"domain": "d", "judge": "j", "protocol": "p", "target": "t", "y": y, "f": f}], cfg, rng)
    assert t.full_rho_abs_rel_err.iloc[0] < 0.12 and t.ess_observed.iloc[0] > 2.0   # law slightly over-predicts at high rho


def test_reliability_ceiling_spearman_brown():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(400):
        true = rng.integers(0, 5)
        for a in range(3):
            rows.append({"item_key": i, "annotator": a, "attribute": "helpfulness",
                         "rating": int(np.clip(true + rng.integers(-1, 2), 0, 4))})
    c = law.reliability_ceiling(pd.DataFrame(rows), "helpfulness", 1)
    b = c["binary"]
    assert c["available"] and 0 < b["r1_single_annotator"] < b["rk_consensus"] < 1
    assert abs(b["ess_max"] - 1 / (1 - b["rk_consensus"])) < 1e-9


def test_edgeworth_correction_raises_upper_bound_for_rare_defects():
    rng = np.random.default_rng(2)
    yl = (rng.random(200) < 0.1).astype(float)
    e, se = yl.mean(), yl.std(ddof=1) / np.sqrt(200)
    assert certification.ec_upper(e, se, yl, 1.2816) > e + 1.2816 * se
