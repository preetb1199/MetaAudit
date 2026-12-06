"""Persistent, multi-process & thread-safe aggregate campaign + portfolio budget ledger.

Enforces BOTH:
  1. A single hard USD campaign cap (e.g. $15.00) across an entire multi-stage campaign
     (pilot, retries, generation, and judging combined), AND
  2. The centralized cross-workspace portfolio cap ($1,000.00 at ~/.research_budget/portfolio_ledger.sqlite)
     so concurrent research workspaces can never independently exceed the global portfolio ceiling.

Uses SQLite WAL + explicit BEGIN IMMEDIATE transactions so multi-threaded and multi-process
callers atomically account for committed spend and DB-backed in-flight reservations."""
from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path


class BudgetExceeded(RuntimeError):
    """Raised before dispatching a call whose worst-case reservation would breach a budget cap."""


DEFAULT_PORTFOLIO_DB = str(Path.home() / ".research_budget" / "portfolio_ledger.sqlite")
DEFAULT_PORTFOLIO_CAP_USD = 1000.0


class PortfolioBudgetLedger:
    """Shared cross-workspace SQLite WAL ledger enforcing the global $1,000 portfolio ceiling."""

    def __init__(self, path: str = DEFAULT_PORTFOLIO_DB, cap_usd: float = DEFAULT_PORTFOLIO_CAP_USD):
        self.path = path
        self.cap_usd = float(cap_usd)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        try:
            os.chmod(os.path.dirname(path), 0o700)
        except OSError:
            pass
        self.conn = sqlite3.connect(path, timeout=30.0, isolation_level=None, check_same_thread=False)
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS portfolio_meta ("
            "key TEXT PRIMARY KEY, value TEXT)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS portfolio_ledger ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "ts_utc TEXT, project TEXT, campaign TEXT, label TEXT, "
            "status TEXT, reserved_usd REAL, actual_usd REAL, note TEXT)"
        )
        self.conn.execute(
            "INSERT OR IGNORE INTO portfolio_meta (key, value) VALUES ('cap_usd', ?)",
            (str(self.cap_usd),),
        )
        self.conn.execute(
            "INSERT OR IGNORE INTO portfolio_meta (key, value) VALUES ('other_projects_expenditure_unknown', 'true')"
        )
        self.lock = threading.Lock()

    def ensure_historical(self, project: str, campaign: str, label: str, actual_usd: float, note: str) -> None:
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                row = self.conn.execute(
                    "SELECT id FROM portfolio_ledger WHERE project=? AND campaign=? AND label=? AND status='historical'",
                    (project, campaign, label),
                ).fetchone()
                if row is None:
                    ts = datetime.now(timezone.utc).isoformat()
                    self.conn.execute(
                        "INSERT INTO portfolio_ledger (ts_utc, project, campaign, label, status, reserved_usd, actual_usd, note) "
                        "VALUES (?, ?, ?, ?, 'historical', 0.0, ?, ?)",
                        (ts, project, campaign, label, float(actual_usd), note[:200]),
                    )
                self.conn.execute("COMMIT")
            except Exception:
                try:
                    self.conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def reserve(self, project: str, campaign: str, label: str, est_usd: float) -> int:
        est = max(float(est_usd), 0.0)
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                committed, in_flight = self.conn.execute(
                    "SELECT "
                    "COALESCE(SUM(CASE WHEN status != 'reserved' THEN actual_usd ELSE 0.0 END), 0.0), "
                    "COALESCE(SUM(CASE WHEN status = 'reserved' THEN reserved_usd ELSE 0.0 END), 0.0) "
                    "FROM portfolio_ledger"
                ).fetchone()
                committed, in_flight = float(committed), float(in_flight)
                if committed + in_flight + est > self.cap_usd + 1e-9:
                    self.conn.execute("ROLLBACK")
                    raise BudgetExceeded(
                        f"Global portfolio cap ${self.cap_usd:.2f} reached "
                        f"(known_committed=${committed:.4f}, in_flight=${in_flight:.4f}, next_est=${est:.4f})"
                    )
                ts = datetime.now(timezone.utc).isoformat()
                cur = self.conn.execute(
                    "INSERT INTO portfolio_ledger (ts_utc, project, campaign, label, status, reserved_usd, actual_usd, note) "
                    "VALUES (?, ?, ?, ?, 'reserved', ?, 0.0, '')",
                    (ts, project, campaign, label, est),
                )
                pid = int(cur.lastrowid)
                self.conn.execute("COMMIT")
                return pid
            except BudgetExceeded:
                raise
            except Exception:
                try:
                    self.conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def reconcile(self, pid: int, actual_usd: float, status: str = "ok", note: str = "") -> None:
        act = max(float(actual_usd), 0.0)
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                self.conn.execute(
                    "UPDATE portfolio_ledger SET status=?, actual_usd=?, note=? WHERE id=?",
                    (status, act, note[:200], pid),
                )
                self.conn.execute("COMMIT")
            except Exception:
                try:
                    self.conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def summary(self) -> dict:
        with self.lock:
            rows = self.conn.execute(
                "SELECT project, status, COUNT(*), COALESCE(SUM(actual_usd), 0.0) "
                "FROM portfolio_ledger WHERE status != 'reserved' GROUP BY project, status"
            ).fetchall()
            inf_row = self.conn.execute(
                "SELECT COALESCE(SUM(reserved_usd), 0.0) FROM portfolio_ledger WHERE status = 'reserved'"
            ).fetchone()
            meta = dict(self.conn.execute("SELECT key, value FROM portfolio_meta").fetchall())
            by_proj: dict[str, float] = {}
            committed = 0.0
            for proj, _st, _cnt, usd in rows:
                by_proj[proj] = by_proj.get(proj, 0.0) + float(usd)
                committed += float(usd)
            in_flight = float(inf_row[0] if inf_row else 0.0)
            return {
                "portfolio_cap_usd": self.cap_usd,
                "known_committed_usd": committed,
                "in_flight_reserved_usd": in_flight,
                "known_remaining_usd": max(0.0, self.cap_usd - committed - in_flight),
                "other_projects_expenditure_unknown": meta.get("other_projects_expenditure_unknown", "true") == "true",
                "by_project_usd": by_proj,
            }


class CampaignBudgetLedger:
    def __init__(
        self,
        path: str,
        cap_usd: float,
        *,
        project: str = "MetaAudit",
        campaign: str = "strategy_b",
        portfolio_path: str | None = DEFAULT_PORTFOLIO_DB,
        portfolio_cap_usd: float = DEFAULT_PORTFOLIO_CAP_USD,
    ):
        self.path = path
        self.cap_usd = float(cap_usd)
        self.project = project
        self.campaign = campaign
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # isolation_level=None enables explicit BEGIN IMMEDIATE / COMMIT transactions
        self.conn = sqlite3.connect(path, timeout=30.0, isolation_level=None, check_same_thread=False)
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS ledger ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "ts_utc TEXT, label TEXT, status TEXT, "
            "reserved_usd REAL, actual_usd REAL, note TEXT)"
        )
        self.lock = threading.Lock()
        self._portfolio_ids: dict[int, int] = {}
        self.portfolio: PortfolioBudgetLedger | None = None
        if portfolio_path and os.environ.get("METAAUDIT_DISABLE_PORTFOLIO_LEDGER") != "1":
            # Avoid silently creating ~/.research_budget on fresh public machines unless explicitly
            # configured via METAAUDIT_PORTFOLIO_LEDGER, a custom path, or an existing directory.
            p_dir = os.path.dirname(portfolio_path) or "."
            explicit = bool(os.environ.get("METAAUDIT_PORTFOLIO_LEDGER")) or (portfolio_path != DEFAULT_PORTFOLIO_DB)
            if explicit or os.path.isdir(p_dir):
                try:
                    self.portfolio = PortfolioBudgetLedger(portfolio_path, cap_usd=portfolio_cap_usd)
                except (OSError, sqlite3.Error):
                    # Inside read-only sandboxes or read-only portfolio DBs
                    self.portfolio = None

    def committed_usd(self) -> float:
        with self.lock:
            row = self.conn.execute(
                "SELECT COALESCE(SUM(actual_usd), 0.0) FROM ledger WHERE status != 'reserved'"
            ).fetchone()
            return float(row[0] if row else 0.0)

    def reserved_usd(self) -> float:
        with self.lock:
            row = self.conn.execute(
                "SELECT COALESCE(SUM(reserved_usd), 0.0) FROM ledger WHERE status = 'reserved'"
            ).fetchone()
            return float(row[0] if row else 0.0)

    def reserve(self, label: str, est_usd: float) -> int:
        """Atomically reserve worst-case `est_usd` in both campaign AND global portfolio ledgers."""
        est = max(float(est_usd), 0.0)
        pid: int | None = None
        if self.portfolio is not None:
            pid = self.portfolio.reserve(self.project, self.campaign, label, est)
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                committed, in_flight = self.conn.execute(
                    "SELECT "
                    "COALESCE(SUM(CASE WHEN status != 'reserved' THEN actual_usd ELSE 0.0 END), 0.0), "
                    "COALESCE(SUM(CASE WHEN status = 'reserved' THEN reserved_usd ELSE 0.0 END), 0.0) "
                    "FROM ledger"
                ).fetchone()
                committed = float(committed)
                in_flight = float(in_flight)
                if committed + in_flight + est > self.cap_usd + 1e-9:
                    self.conn.execute("ROLLBACK")
                    if self.portfolio is not None and pid is not None:
                        self.portfolio.reconcile(pid, 0.0, status="cancelled_campaign_cap")
                    raise BudgetExceeded(
                        f"Aggregate campaign cap ${self.cap_usd:.2f} reached "
                        f"(committed=${committed:.4f}, in_flight=${in_flight:.4f}, next_est=${est:.4f})"
                    )
                ts = datetime.now(timezone.utc).isoformat()
                cur = self.conn.execute(
                    "INSERT INTO ledger (ts_utc, label, status, reserved_usd, actual_usd, note) "
                    "VALUES (?, ?, 'reserved', ?, 0.0, '')",
                    (ts, label, est),
                )
                rid = int(cur.lastrowid)
                self.conn.execute("COMMIT")
                if pid is not None:
                    self._portfolio_ids[rid] = pid
                return rid
            except BudgetExceeded:
                raise
            except Exception:
                try:
                    self.conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                if self.portfolio is not None and pid is not None:
                    self.portfolio.reconcile(pid, 0.0, status="cancelled_error")
                raise

    def reconcile(self, res_id: int, actual_usd: float, status: str = "ok", note: str = "") -> None:
        """Atomically release reservation `res_id` and record actual cost in both ledgers."""
        act = max(float(actual_usd), 0.0)
        pid: int | None = None
        with self.lock:
            pid = self._portfolio_ids.pop(res_id, None)
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                self.conn.execute(
                    "UPDATE ledger SET status=?, actual_usd=?, note=? WHERE id=?",
                    (status, act, note[:200], res_id),
                )
                self.conn.execute("COMMIT")
            except Exception:
                try:
                    self.conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
        if self.portfolio is not None and pid is not None:
            self.portfolio.reconcile(pid, act, status=status, note=note)

    def summary(self) -> dict:
        with self.lock:
            rows = self.conn.execute(
                "SELECT label, status, COUNT(*), COALESCE(SUM(actual_usd), 0.0) "
                "FROM ledger WHERE status != 'reserved' GROUP BY label, status"
            ).fetchall()
            inf_row = self.conn.execute(
                "SELECT COALESCE(SUM(reserved_usd), 0.0) FROM ledger WHERE status = 'reserved'"
            ).fetchone()
            committed = sum(float(r[3]) for r in rows)
            in_flight = float(inf_row[0] if inf_row else 0.0)
            by_label: dict[str, float] = {}
            n_ok = n_fail = 0
            for lab, st, cnt, usd in rows:
                by_label[lab] = by_label.get(lab, 0.0) + float(usd)
                if st == "ok":
                    n_ok += int(cnt)
                else:
                    n_fail += int(cnt)
            out = {
                "cap_usd": self.cap_usd,
                "committed_usd": committed,
                "in_flight_reserved_usd": in_flight,
                "remaining_usd": max(0.0, self.cap_usd - committed - in_flight),
                "n_ok": n_ok,
                "n_failed_or_retry": n_fail,
                "by_label_usd": by_label,
            }
            if self.portfolio is not None:
                out["portfolio"] = self.portfolio.summary()
            return out
