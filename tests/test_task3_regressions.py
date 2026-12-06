"""Regression tests added during Task 3 independent pre-release audit."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from metaaudit.analysis import dorner
from metaaudit.data.tasks import sympy_equiv
from metaaudit.judges.budget import CampaignBudgetLedger
from metaaudit.judges.runner import Job, run_jobs
from metaaudit.report import _macros
from metaaudit.store import write_tables


def test_sympy_equiv_rejects_close_wrong_rationals():
    # Regression for math-000271: 28759/499500 ~= 0.05757557 vs 19/330 ~= 0.05757576 (diff < 1e-6)
    assert sympy_equiv(r"\frac{28759}{499500}", r"\frac{19}{330}") is False
    assert sympy_equiv(r"\frac{2}{4}", r"\frac{1}{2}") is True
    assert sympy_equiv(r"19941989", r"19941993") is False


def test_mlx_only_run_jobs_no_unbound_dead(monkeypatch, tmp_path):
    """MLX-only configs must not raise UnboundLocalError on `dead`."""
    class _FakeMLX:
        def __init__(self, spec, cache, http_client=None, ledger=None):
            self.name = spec["name"]
            self.model = spec["model"]
            self.max_tokens = int(spec.get("max_tokens", 64))
            self.spent = 0.0

        def params(self):
            return {"max_tokens": self.max_tokens}

        def cache_key(self, messages, max_tokens_override=None):
            return f"k-{messages[0]['content']}-{max_tokens_override}"

        def complete(self, messages, meta=None, max_tokens_override=None):
            return {
                "text": '{"score": 1, "rationale": "ok"}',
                "logprobs": None, "tin": 10, "tout": 5, "cost": 0.0, "unit_cost": 0.0, "cached": False,
            }

    import metaaudit.judges.mlx_local as mlx_mod
    monkeypatch.setattr(mlx_mod, "LocalMLXJudge", _FakeMLX)

    cfg = {
        "budget_usd": 1.0,
        "data": {"defect_threshold": 0},
        "judges": [{"name": "local-qwen", "backend": "mlx", "model": "mlx-community/mock", "max_tokens": 64}],
    }
    jobs = [
        Job(judge="local-qwen", kind="score", item_id="i1", protocol="verify",
            spotlight=False, variant="orig", order="ab",
            messages=[{"role": "user", "content": "check"}]),
    ]
    df = run_jobs(cfg, jobs, str(tmp_path / "cache.sqlite"))
    assert len(df) == 1
    assert df.attrs.get("dropped_judges") == []
    assert bool(df["parse_ok"].iloc[0]) is True


def test_store_drops_stale_tables_on_empty_df(tmp_path):
    db = str(tmp_path / "metaaudit.sqlite")
    write_tables(db, {"t_keep": pd.DataFrame({"a": [1]}), "t_stale": pd.DataFrame({"x": [2]})})
    write_tables(db, {"t_keep": pd.DataFrame({"a": [3]}), "t_stale": pd.DataFrame()})
    con = sqlite3.connect(db)
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    con.close()
    assert "t_keep" in names
    assert "t_stale" not in names


def test_portfolio_ledger_no_fresh_machine_side_effect_and_readonly_safe(monkeypatch, tmp_path):
    monkeypatch.delenv("METAAUDIT_DISABLE_PORTFOLIO_LEDGER", raising=False)
    monkeypatch.delenv("METAAUDIT_PORTFOLIO_LEDGER", raising=False)

    # 1. Default path whose parent dir does NOT exist must not silently create ~/.research_budget
    missing_default = str(tmp_path / "nonexistent_home_dir" / "portfolio_ledger.sqlite")
    import metaaudit.judges.budget as bmod
    monkeypatch.setattr(bmod, "DEFAULT_PORTFOLIO_DB", missing_default)
    led = CampaignBudgetLedger(str(tmp_path / "c1.sqlite"), 5.0, campaign="unit_test", portfolio_path=missing_default)
    assert led.portfolio is None
    assert not Path(missing_default).parent.exists()

    # 2. Read-only existing portfolio SQLite must fall back gracefully without raising sqlite3.Error
    ro_db = tmp_path / "ro_portfolio.sqlite"
    sqlite3.connect(ro_db).close()
    os.chmod(ro_db, 0o444)
    try:
        led2 = CampaignBudgetLedger(str(tmp_path / "c2.sqlite"), 5.0, campaign="unit_test", portfolio_path=str(ro_db))
        assert led2.portfolio is None
    finally:
        os.chmod(ro_db, 0o644)


def test_dorner_regression_twoway_se_and_macros_verdict_hten():
    rng = np.random.default_rng(42)
    rows = []
    for dom in ["math", "code", "trivia"]:
        for gen in ["g1", "g2", "g3"]:
            for j in ["j1", "j2", "j3"]:
                eps = float(rng.uniform(0.4, 1.5))
                rows.append({
                    "domain": dom, "generator": gen, "judge": j,
                    "judge_reasoning": j == "j3",
                    "self_audit": (gen == "g1" and j == "j1"),
                    "eps_soft": eps, "tau_soft": 1.6 / eps,
                })
    rg = dorner.regression(pd.DataFrame(rows))
    assert {"se_hc1", "se_twoway", "p_t_hc1", "df_t"}.issubset(set(rg.columns))
    assert (rg["se_twoway"] >= rg["se_hc1"] - 1e-12).all()

    tex = _macros(
        {"run_name": "t", "primary": {"judge": "j1", "protocol": "p1"}, "data": {}},
        {"H10_active": {"verdict": "FAIL"}},
        {"judge_validation": pd.DataFrame()},
        {},
    )
    assert r"\newcommand{\VerdictHten}{FAIL}" in tex
