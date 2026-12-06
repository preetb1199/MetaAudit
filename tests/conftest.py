"""Pytest configuration: isolate unit tests from the real ~/.research_budget/portfolio_ledger.sqlite."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_portfolio_ledger(monkeypatch):
    monkeypatch.setenv("METAAUDIT_DISABLE_PORTFOLIO_LEDGER", "1")
