"""SQLite record of every decision the paper runner makes, plus the account equity trail."""

from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

from trader.feed import GapFill
from trader.risk import Decision, OrderIntent

JOURNAL_FILE = Path("journal.db")

_EVENTS = """
CREATE TABLE IF NOT EXISTS events (
    ts TEXT NOT NULL, symbol TEXT NOT NULL, strategy TEXT NOT NULL, target REAL NOT NULL,
    side TEXT, notional_usd REAL, allowed INTEGER, reason TEXT, order_id TEXT
)
"""
_EQUITY = "CREATE TABLE IF NOT EXISTS equity (ts TEXT NOT NULL, equity_usd REAL NOT NULL)"
_FEED = """
CREATE TABLE IF NOT EXISTS feed (
    ts TEXT NOT NULL, symbol TEXT NOT NULL, missing INTEGER NOT NULL, filled INTEGER NOT NULL
)
"""


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _today() -> str:
    return dt.datetime.now(dt.timezone.utc).date().isoformat()


class Journal:
    def __init__(self, path: Path = JOURNAL_FILE) -> None:
        # The paper runner writes from a single worker thread, not the thread that opened the file.
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(_EVENTS)
        self._db.execute(_EQUITY)
        self._db.execute(_FEED)
        self._db.commit()

    def record_gap(self, gap: GapFill) -> None:
        self._db.execute("INSERT INTO feed VALUES (?,?,?,?)", (_now(), gap.symbol, gap.missing, gap.filled))
        self._db.commit()

    def gaps_today(self, symbol: str) -> tuple[int, int]:
        """(holes seen in the stream, minutes the backfill could not recover) for one symbol today."""
        row = self._db.execute(
            "SELECT COUNT(*), COALESCE(SUM(missing - filled), 0) FROM feed WHERE symbol = ? AND substr(ts, 1, 10) = ?",
            (symbol, _today()),
        ).fetchone()
        return int(row[0]), int(row[1])

    def record(
        self, symbol: str, strategy: str, target: float, intent: OrderIntent | None,
        decision: Decision | None, order_id: str | None,
    ) -> None:
        self._db.execute(
            "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)",
            (
                _now(), symbol, strategy, target,
                intent.side if intent else None,
                intent.notional_usd if intent else None,
                int(decision.allowed) if decision else None,
                decision.reason if decision else None,
                order_id,
            ),
        )
        self._db.commit()

    def orders_today(self) -> int:
        row = self._db.execute(
            "SELECT COUNT(*) FROM events WHERE order_id IS NOT NULL AND substr(ts, 1, 10) = ?", (_today(),)
        ).fetchone()
        return int(row[0])

    def counts_today(self, symbol: str) -> tuple[int, int]:
        """(bars evaluated, orders blocked) for one symbol today."""
        row = self._db.execute(
            "SELECT COUNT(*), COALESCE(SUM(allowed = 0), 0) FROM events WHERE symbol = ? AND substr(ts, 1, 10) = ?",
            (symbol, _today()),
        ).fetchone()
        return int(row[0]), int(row[1])

    def record_equity(self, equity_usd: float) -> None:
        self._db.execute("INSERT INTO equity VALUES (?, ?)", (_now(), equity_usd))
        self._db.commit()

    def drawdown_usd(self, equity_usd: float) -> float:
        """How far `equity_usd` sits below the highest equity ever recorded."""
        peak = self._db.execute("SELECT MAX(equity_usd) FROM equity").fetchone()[0]
        return max(0.0, float(peak) - equity_usd) if peak is not None else 0.0
