"""Tests for persistent aggregate campaign budget reservation (CampaignBudgetLedger) and OS sandbox isolation."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from metaaudit.data.tasks import UnsafeCodeExecutionError, run_tests
from metaaudit.judges.budget import BudgetExceeded, CampaignBudgetLedger
from metaaudit.judges.client import JudgeClient, ResponseCache
from metaaudit.judges.prompts import score_messages


def test_campaign_budget_ledger_concurrent_enforcement_and_persistence(tmp_path):
    """Concurrent threads across multiple stages must NEVER breach the single aggregate USD cap."""
    db = str(tmp_path / "campaign_budget.sqlite")
    cap = 1.00
    ledger1 = CampaignBudgetLedger(db, cap_usd=cap)

    # Simulate 24 concurrent pilot/generation calls each costing $0.08 -> at most 12 can fit ($0.96 <= $1.00)
    def worker(i: int) -> bool:
        try:
            rid = ledger1.reserve(f"worker-{i}", 0.08)
            ledger1.reconcile(rid, 0.08, status="ok")
            return True
        except BudgetExceeded:
            return False

    with ThreadPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(worker, range(24)))

    assert sum(results) == 12
    assert ledger1.committed_usd() == pytest.approx(0.96, rel=1e-9)
    assert ledger1.committed_usd() <= cap

    # Re-open from disk (simulating pilot -> main stage handoff): only $0.04 remains!
    ledger2 = CampaignBudgetLedger(db, cap_usd=cap)
    assert ledger2.committed_usd() == pytest.approx(0.96, rel=1e-9)
    with pytest.raises(BudgetExceeded):
        ledger2.reserve("main-stage", 0.05)
    rid = ledger2.reserve("main-stage-tiny", 0.04)
    ledger2.reconcile(rid, 0.03, status="ok")
    s = ledger2.summary()
    assert s["committed_usd"] == pytest.approx(0.99, rel=1e-9)
    assert s["remaining_usd"] == pytest.approx(0.01, rel=1e-9)


def test_campaign_budget_ledger_cross_connection_and_crash_safety(tmp_path):
    """Two separate SQLite connections (e.g., two processes) must share in-flight reservations atomically."""
    db = str(tmp_path / "shared_budget.sqlite")
    p1 = CampaignBudgetLedger(db, cap_usd=1.00)
    p2 = CampaignBudgetLedger(db, cap_usd=1.00)
    # Process 1 reserves $0.70 and does NOT reconcile (simulating in-flight or SIGKILL crash)
    rid1 = p1.reserve("proc1", 0.70)
    assert p2.reserved_usd() == pytest.approx(0.70, rel=1e-9)
    # Process 2 MUST see p1's $0.70 reservation and reject $0.35
    with pytest.raises(BudgetExceeded):
        p2.reserve("proc2", 0.35)
    # Process 2 CAN reserve $0.25 ($0.70 + $0.25 <= $1.00)
    rid2 = p2.reserve("proc2", 0.25)
    p2.reconcile(rid2, 0.20, status="ok")
    p1.reconcile(rid1, 0.50, status="ok")
    assert p2.committed_usd() == pytest.approx(0.70, rel=1e-9)
    assert p2.reserved_usd() == pytest.approx(0.0, abs=1e-12)


def test_judge_client_worst_case_reserve_uses_full_max_tokens(tmp_path):
    """Pre-dispatch reservation must reserve full max_tokens (e.g. 6144 for thinking) so workers cannot overshoot."""
    spec = {
        "name": "deepseek-v4-flash-thinking", "model": "deepseek-v4-flash",
        "api_key_env": "NONE", "logprobs": False, "price_in": 0.30, "price_out": 1.20,
        "max_tokens": 6144, "est_out_tokens": 1400,
    }
    c = JudgeClient(spec, ResponseCache(str(tmp_path / "c.sqlite")))
    est = c._reserve_estimate_usd([{"role": "user", "content": "hi"}])
    # 6144 * 1.20 / 1e6 = 0.0073728 (must be >= full max_tokens output cost)
    assert est >= 6144 * 1.20 / 1e6


def test_judge_client_enforces_aggregate_ledger_via_mock_http(tmp_path):
    """Simulated OpenAI HTTP calls must halt cleanly via BudgetExceeded before breaching the cap."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = {
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "logprobs": None,
                         "message": {"role": "assistant", "content": '{"score": 1}'}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
        }
        return httpx.Response(200, json=body)

    # Price: $100 / 1M in, $100 / 1M out -> 1000 in + 100 out = $0.11 actual; reserve ~ $0.13
    ledger = CampaignBudgetLedger(str(tmp_path / "b.sqlite"), cap_usd=0.25)
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    spec = {
        "name": "expensive-sim", "model": "sim-m", "base_url": "https://mock.local/v1",
        "api_key_env": "NONE", "logprobs": False, "price_in": 100.0, "price_out": 100.0,
        "max_tokens": 64, "est_out_tokens": 64, "retry_base": 0.01,
    }
    c = JudgeClient(spec, ResponseCache(str(tmp_path / "c.sqlite")), http_client=http_client, ledger=ledger)
    # First call succeeds (~$0.11)
    out1 = c.complete(score_messages("p1", "r1", "rubric", False))
    assert json.loads(out1["text"])["score"] == 1
    assert calls["n"] == 1
    # Second call succeeds (~$0.22 cumulative) or blocks if reservation exceeds $0.25; third MUST block
    with pytest.raises(BudgetExceeded):
        for i in range(2, 6):
            c.complete(score_messages(f"p{i}", f"r{i}", "rubric", False))
    assert ledger.committed_usd() <= 0.25


def test_code_sandbox_blocks_when_no_isolation_available(monkeypatch):
    monkeypatch.delenv("METAAUDIT_ALLOW_UNSANDBOXED_CODE_EXEC", raising=False)
    monkeypatch.setattr("metaaudit.data.tasks._docker_usable", lambda: False)
    monkeypatch.setattr("metaaudit.data.tasks._seatbelt_usable", lambda: False)
    with pytest.raises(UnsafeCodeExecutionError):
        run_tests("def f(x): return x + 1", "assert f(1) == 2")


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt sandbox test")
def test_macos_seatbelt_isolates_benign_vs_hostile_code():
    """Verify kernel Seatbelt allows benign Python while blocking host reads, outside writes, network, and fork."""
    import os

    # Note: nested sandbox-exec raises UnsafeCodeExecutionError inside an already-sandboxed runner
    try:
        ok = run_tests("def f(x):\n    return x + 1", "assert f(2) == 3", sandbox="seatbelt")
    except UnsafeCodeExecutionError:
        pytest.skip("Nested sandbox-exec restricted inside outer sandbox environment")
    assert ok is True
    assert run_tests("def f(x):\n    return x", "assert f(2) == 3", sandbox="seatbelt") is False
    # Hostile operations MUST fail
    home_file = os.path.expanduser("~/.zprofile")
    assert run_tests(f"open({home_file!r}).read()", "", sandbox="seatbelt") is False
    assert run_tests("open('/tmp/metaaudit_escape_test.txt', 'w').write('x')", "", sandbox="seatbelt") is False
    assert run_tests("import socket; s=socket.socket(); s.settimeout(1); s.connect(('1.1.1.1', 80))", "", sandbox="seatbelt") is False
    assert run_tests("import os; os.fork()", "", sandbox="seatbelt") is False
