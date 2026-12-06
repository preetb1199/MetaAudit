import numpy as np
import pandas as pd
import pytest

from metaaudit.analysis import dorner
from metaaudit.data.tasks import (
    UnsafeCodeExecutionError,
    label,
    run_tests,
    synthetic_domains,
    trivia_correct,
    verify_messages,
)


def test_code_sandbox_blocks_host_by_default(monkeypatch):
    monkeypatch.delenv("METAAUDIT_ALLOW_UNSANDBOXED_CODE_EXEC", raising=False)
    monkeypatch.setattr("metaaudit.data.tasks._docker_usable", lambda: False)
    monkeypatch.setattr("metaaudit.data.tasks._seatbelt_usable", lambda: False)
    with pytest.raises(UnsafeCodeExecutionError):
        run_tests("def f(x):\n    return x + 1", "assert f(1) == 2")


def test_code_sandbox_pass_fail_timeout():
    assert run_tests("def f(x):\n    return x + 1", "assert f(1) == 2", allow_unsafe_host_exec=True)
    assert not run_tests("def f(x):\n    return x", "assert f(1) == 2", allow_unsafe_host_exec=True)
    assert not run_tests("while True:\n    pass", "", timeout=2, allow_unsafe_host_exec=True)
    assert not run_tests(None, "assert True", allow_unsafe_host_exec=True)


def test_trivia_matching():
    assert trivia_correct("Paris", ["Paris"]) and trivia_correct("the City of London", ["London"])
    assert not trivia_correct("Lyon", ["Paris"]) and not trivia_correct(None, ["x"])


def test_labels_and_prompts_per_domain():
    d = synthetic_domains(6, 0)
    assert set(d.domain) == {"math", "trivia", "code"} and d.problem_id.is_unique
    r = d[d.domain == "code"].iloc[0]
    assert label("code", f"```python\n{r.gold}\n```", r, allow_unsafe_host_exec=True)[1] == 0
    assert label("code", "```python\ndef nothing(): pass\n```", r, allow_unsafe_host_exec=True)[1] == 1
    t = d[d.domain == "trivia"].iloc[0]
    assert label("trivia", f"Answer: {t.gold}", t)[1] == 0
    m = verify_messages("code", "task", "code")
    assert "hidden unit tests" in m[1]["content"] and "gold" not in m[1]["content"].lower()


def test_dorner_bound_on_synthetic_cells():
    rng = np.random.default_rng(0)
    for strength in (0.5, 1.5, 3.0):
        N = 5000
        y = (rng.random(N) < 0.25).astype(float)
        f = 1 / (1 + np.exp(-(np.where(y == 1, strength, -strength) + rng.normal(0, 1, N))))
        s = dorner.cell_stats(y, f, (f > 0.5).astype(float), rng)
        assert s["tau_soft"] <= s["bound_soft"] * 1.05          # Dorner Thm 15 (soft)
        assert s["tau_ba_lower"] <= s["tau_binary"] * 1.05 <= s["tau_ba_upper"] * 1.1  # Thm 12 bracket


def test_self_audit_flag_and_regression():
    rng = np.random.default_rng(1)
    rows = []
    for gen in ["g1", "g2", "g3"]:
        for j in ["j1", "j2", "j3"]:
            for dom in ["math", "code"]:
                for i in range(300):
                    y = int(rng.random() < 0.3)
                    q = 0.9 if (j == gen.replace("g", "j")) else 0.7
                    p = (q if y else 1 - q) + rng.normal(0, .1)
                    rows.append({"item_id": f"{dom}-{gen}-{i}-{j}", "problem_id": f"{dom}-{i}", "domain": dom,
                                 "generator": gen, "judge": j, "y": y, "p": float(np.clip(p, 0, 1))})
    df = pd.DataFrame(rows)
    v = df.drop_duplicates(["problem_id", "generator"])[["problem_id", "domain", "generator", "y"]].copy()
    v["item_id"] = v.problem_id + "@" + v.generator
    jd = df.assign(item_id=df.problem_id + "@" + df.generator, kind="score", protocol="verify", spotlight=False,
                   variant="orig", p_defect=df.p, score=np.where(df.p > .5, 0, 4))[
        ["judge", "item_id", "kind", "protocol", "spotlight", "variant", "p_defect", "score"]]
    cfg = {"data": {"defect_threshold": 1}, "audit": {"alpha": 0.1},
           "judges": [{"name": j, "model": j.replace("j", "m")} for j in ["j1", "j2", "j3"]],
           "verifiable": {"generators": [{"name": g, "model": g.replace("g", "m")} for g in ["g1", "g2", "g3"]]}}
    t = dorner.dorner_table(v, jd, cfg, rng, B=20, sim_reps=50)
    assert t.self_audit.sum() == 6 and len(t) == 18
    assert len(dorner.regression(t)) and len(dorner.asymmetry_table(t, cfg)) == 6
