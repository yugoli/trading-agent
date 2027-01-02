"""SQLite record of every decision the paper runner makes, plus the account equity trail."""

from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

from trader.feed import GapFill
from trader.microstructure import Gauges
from trader.risk import Decision, OrderIntent
from trader.slippage import SlippageRecord, missed_move_bps, slippage_bps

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
_FILLS = """
CREATE TABLE IF NOT EXISTS fills (
    order_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    symbol TEXT NOT NULL,
    strategy TEXT NOT NULL,
    side TEXT NOT NULL,
    bar_ts TEXT,
    signal_price REAL,
    bar_open REAL,
    fill_price REAL,
    filled_qty REAL,
    fill_ts TEXT,
    slip_vs_signal_bps REAL,
    slip_vs_open_bps REAL,
    order_status TEXT,
    order_type TEXT,
    limit_price REAL,
    followup_price REAL,
    missed_move_bps REAL
)
"""

_FILLS_MIGRATIONS = (
    ("order_status", "TEXT"),
    ("order_type", "TEXT"),
    ("limit_price", "REAL"),
    ("followup_price", "REAL"),
    ("missed_move_bps", "REAL"),
    ("arrival_mid", "REAL"),
    ("slip_vs_mid_bps", "REAL"),
)

_GAUGES = """
CREATE TABLE IF NOT EXISTS gauges (
    ts TEXT NOT NULL, symbol TEXT NOT NULL, strategy TEXT NOT NULL, decided_at TEXT NOT NULL,
    mode TEXT NOT NULL, wants_entry INTEGER NOT NULL, action TEXT NOT NULL, flags TEXT NOT NULL,
    spread_bps REAL, amihud_ratio REAL, rv_ratio REAL, volume_z REAL, vwap REAL, mid REAL,
    stress REAL NOT NULL, size_mult REAL NOT NULL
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
        self._db.execute(_FILLS)
        self._db.execute(_GAUGES)
        existing_cols = {row[1] for row in self._db.execute("PRAGMA table_info(fills)").fetchall()}
        for col, col_type in _FILLS_MIGRATIONS:
            if col not in existing_cols:
                self._db.execute(f"ALTER TABLE fills ADD COLUMN {col} {col_type}")
        self._db.commit()

    def record_gap(self, gap: GapFill) -> None:
        self._db.execute("INSERT INTO feed VALUES (?,?,?,?)", (_now(), gap.symbol, gap.missing, gap.filled))
        self._db.commit()

    def record_gauges(
        self, symbol: str, strategy: str, decided_at: str, mode: str, wants_entry: bool, gauges: Gauges, mid: float | None
    ) -> None:
        g = gauges
        self._db.execute(
            "INSERT INTO gauges VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                _now(), symbol, strategy, decided_at, mode, int(wants_entry), g.action, ",".join(g.flags),
                g.spread_bps, g.amihud_ratio, g.rv_ratio, g.volume_z, g.vwap, mid, g.stress, g.size_mult,
            ),
        )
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

    def record_order_ref(
        self,
        order_id: str,
        symbol: str,
        strategy: str,
        side: str,
        bar_ts: str | None,
        signal_price: float | None,
        *,
        order_type: str | None = None,
        limit_price: float | None = None,
        arrival_mid: float | None = None,
    ) -> None:
        """Record reference price, arrival midpoint, order type/limit, and signal bar timestamp on submit."""
        self._db.execute(
            """
            INSERT OR IGNORE INTO fills
                (order_id, ts, symbol, strategy, side, bar_ts, signal_price, order_type, limit_price, arrival_mid)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (order_id, _now(), symbol, strategy, side, bar_ts, signal_price, order_type, limit_price, arrival_mid),
        )
        self._db.commit()

    def upsert_fill(
        self,
        order_id: str,
        ts: str,
        symbol: str,
        strategy: str,
        side: str,
        fill_price: float,
        filled_qty: float,
        fill_ts: str,
        bar_ts: str | None = None,
        signal_price: float | None = None,
        bar_open: float | None = None,
        order_status: str = "filled",
        order_type: str | None = None,
        limit_price: float | None = None,
    ) -> None:
        """Store actual broker fill and compute realized slippage in bps."""
        slip_sig = (
            round(slippage_bps(side, signal_price, fill_price), 2)
            if signal_price is not None and signal_price > 0
            else None
        )
        row = self._db.execute("SELECT arrival_mid FROM fills WHERE order_id = ?", (order_id,)).fetchone()
        mid = row[0] if row else None
        slip_mid = round(slippage_bps(side, mid, fill_price), 2) if mid else None
        slip_open = (
            round(slippage_bps(side, bar_open, fill_price), 2)
            if bar_open is not None and bar_open > 0
            else None
        )
        self._db.execute(
            """
            INSERT INTO fills
                (order_id, ts, symbol, strategy, side, bar_ts, signal_price, bar_open,
                 fill_price, filled_qty, fill_ts, slip_vs_signal_bps, slip_vs_open_bps,
                 order_status, order_type, limit_price, slip_vs_mid_bps)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(order_id) DO UPDATE SET
                bar_ts = COALESCE(fills.bar_ts, excluded.bar_ts),
                signal_price = COALESCE(fills.signal_price, excluded.signal_price),
                bar_open = COALESCE(excluded.bar_open, fills.bar_open),
                slip_vs_mid_bps = COALESCE(excluded.slip_vs_mid_bps, fills.slip_vs_mid_bps),
                fill_price = excluded.fill_price,
                filled_qty = excluded.filled_qty,
                fill_ts = excluded.fill_ts,
                slip_vs_signal_bps = COALESCE(excluded.slip_vs_signal_bps, fills.slip_vs_signal_bps),
                slip_vs_open_bps = COALESCE(excluded.slip_vs_open_bps, fills.slip_vs_open_bps),
                order_status = COALESCE(excluded.order_status, fills.order_status),
                order_type = COALESCE(excluded.order_type, fills.order_type),
                limit_price = COALESCE(excluded.limit_price, fills.limit_price)
            """,
            (
                order_id, ts, symbol, strategy, side, bar_ts, signal_price, bar_open,
                fill_price, filled_qty, fill_ts, slip_sig, slip_open,
                order_status, order_type, limit_price, slip_mid,
            ),
        )
        self._db.commit()

    def record_unfilled(
        self,
        order_id: str,
        ts: str,
        symbol: str,
        strategy: str,
        side: str,
        order_status: str,
        *,
        bar_ts: str | None = None,
        signal_price: float | None = None,
        bar_open: float | None = None,
        order_type: str | None = None,
        limit_price: float | None = None,
        followup_price: float | None = None,
    ) -> None:
        """Record a terminal unfilled order (canceled/expired/rejected) and missed-move adverse selection."""
        ref_px = limit_price if (limit_price is not None and limit_price > 0) else (
            signal_price if (signal_price is not None and signal_price > 0) else bar_open
        )
        missed = (
            round(missed_move_bps(side, ref_px, followup_price), 2)
            if ref_px is not None and ref_px > 0 and followup_price is not None and followup_price > 0
            else None
        )
        self._db.execute(
            """
            INSERT INTO fills
                (order_id, ts, symbol, strategy, side, bar_ts, signal_price, bar_open,
                 order_status, order_type, limit_price, followup_price, missed_move_bps)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(order_id) DO UPDATE SET
                bar_ts = COALESCE(fills.bar_ts, excluded.bar_ts),
                signal_price = COALESCE(fills.signal_price, excluded.signal_price),
                bar_open = COALESCE(excluded.bar_open, fills.bar_open),
                order_status = excluded.order_status,
                order_type = COALESCE(excluded.order_type, fills.order_type),
                limit_price = COALESCE(excluded.limit_price, fills.limit_price),
                followup_price = COALESCE(excluded.followup_price, fills.followup_price),
                missed_move_bps = COALESCE(excluded.missed_move_bps, fills.missed_move_bps)
            """,
            (
                order_id, ts, symbol, strategy, side, bar_ts, signal_price, bar_open,
                order_status, order_type, limit_price, followup_price, missed,
            ),
        )
        self._db.commit()

    def unreconciled_orders(self) -> list[dict[str, object]]:
        """Orders missing fill prices and not in a terminal unfilled state."""
        pending_rows = self._db.execute(
            """
            SELECT order_id, ts, symbol, strategy, side, bar_ts, signal_price, bar_open, order_type, limit_price
            FROM fills
            WHERE fill_price IS NULL
              AND (order_status IS NULL OR LOWER(order_status) NOT IN ('canceled', 'cancelled', 'expired', 'rejected'))
            ORDER BY ts ASC
            """
        ).fetchall()
        out: list[dict[str, object]] = [
            {
                "order_id": r[0], "ts": r[1], "symbol": r[2], "strategy": r[3],
                "side": r[4], "bar_ts": r[5], "signal_price": r[6], "bar_open": r[7],
                "order_type": r[8], "limit_price": r[9],
            }
            for r in pending_rows
        ]
        legacy_rows = self._db.execute(
            """
            SELECT e.order_id, e.ts, e.symbol, e.strategy, e.side
            FROM events e
            LEFT JOIN fills f ON f.order_id = e.order_id
            WHERE e.order_id IS NOT NULL AND e.side IS NOT NULL AND f.order_id IS NULL
            ORDER BY e.ts ASC
            """
        ).fetchall()
        for r in legacy_rows:
            out.append(
                {
                    "order_id": r[0], "ts": r[1], "symbol": r[2], "strategy": r[3],
                    "side": r[4], "bar_ts": None, "signal_price": None, "bar_open": None,
                    "order_type": None, "limit_price": None,
                }
            )
        return out

    def slippage_records(
        self, symbol: str | None = None, strategy: str | None = None
    ) -> tuple[SlippageRecord, ...]:
        clauses: list[str] = []
        params: list[object] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if strategy:
            clauses.append("strategy = ?")
            params.append(strategy)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._db.execute(
            f"""
            SELECT order_id, ts, symbol, strategy, side, bar_ts, signal_price, bar_open,
                   fill_price, filled_qty, fill_ts, slip_vs_signal_bps, slip_vs_open_bps,
                   order_status, order_type, limit_price, followup_price, missed_move_bps,
                   arrival_mid, slip_vs_mid_bps
            FROM fills {where}
            ORDER BY ts ASC
            """,
            params,
        ).fetchall()
        return tuple(SlippageRecord(*r) for r in rows)

    def all_sleeve_keys(self) -> tuple[tuple[str, str], ...]:
        """All (strategy, symbol) pairs that ever submitted an order or recorded a fill (live + retired)."""
        rows = self._db.execute(
            """
            SELECT DISTINCT strategy, symbol FROM fills
            UNION
            SELECT DISTINCT strategy, symbol FROM events WHERE order_id IS NOT NULL
            ORDER BY strategy ASC, symbol ASC
            """
        ).fetchall()
        return tuple((str(r[0]), str(r[1]).upper()) for r in rows)

    def order_events(self, strategy: str, symbol: str) -> tuple[tuple[str, str], ...]:
        """Submitted (timestamp, side) pairs for a sleeve from fills/events, sorted chronologically."""
        rows = self._db.execute(
            """
            SELECT COALESCE(bar_ts, ts) AS t, side
            FROM fills
            WHERE strategy = ? AND symbol = ?
            UNION ALL
            SELECT e.ts AS t, e.side
            FROM events e
            LEFT JOIN fills f ON f.order_id = e.order_id
            WHERE e.strategy = ? AND e.symbol = ? AND e.order_id IS NOT NULL AND e.side IS NOT NULL AND f.order_id IS NULL
            ORDER BY t ASC
            """,
            (strategy, symbol.upper(), strategy, symbol.upper()),
        ).fetchall()
        return tuple((str(r[0]), str(r[1]).lower()) for r in rows)
