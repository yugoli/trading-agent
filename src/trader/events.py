"""Dated event calendar (macro releases, earnings, supply events, holidays) for event-aware strategies.

The calendar lives in data/events.csv and is rebuilt with scripts/build_events.py. Every row is a
scheduled date known in advance, so a strategy may look up today's and the next session's events
without peeking at future prices.

Strategies learn their symbol from `bars.attrs["symbol"]` (set by data.load_bars and the live
runner). With no symbol, every event applies, which errs toward trading less.
"""

from __future__ import annotations

import csv
import datetime as dt
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd

EVENTS_FILE = Path(__file__).resolve().parents[2] / "data" / "events.csv"
KINDS = frozenset({
    "fomc", "cpi", "nfp", "pce", "earnings_amc", "earnings_bmo",
    "supply", "holiday", "halfday", "treasury_auction", "ex_dividend",
    "ma_event", "sec_8k", "activist_13d", "insider_buy",
    "lockup_expiry", "index_change", "news_shock", "analyst_revision",
})


class EventsError(ValueError):
    pass


@dataclass(frozen=True)
class Event:
    day: dt.date
    kind: str
    affects: frozenset[str] | None  # None = every symbol
    label: str


@dataclass(frozen=True)
class Calendar:
    events: tuple[Event, ...]

    def days(self, kinds: frozenset[str], symbol: str | None) -> frozenset[dt.date]:
        """Dates with an event of one of `kinds` that applies to `symbol`."""
        return frozenset(e.day for e in self.matching(kinds, symbol))

    def matching(self, kinds: frozenset[str], symbol: str | None) -> tuple[Event, ...]:
        """Events of one of `kinds` that apply to `symbol`."""
        sym = symbol.upper() if symbol else None
        return tuple(
            e for e in self.events
            if e.kind in kinds and (e.affects is None or sym is None or sym in e.affects)
        )

    def next_session(self, day: dt.date) -> dt.date:
        """Next weekday the exchange is open (holidays come from the calendar)."""
        closed = self.days(frozenset({"holiday"}), None)
        nxt = day + dt.timedelta(days=1)
        while nxt.weekday() >= 5 or nxt in closed:
            nxt += dt.timedelta(days=1)
        return nxt


EMPTY = Calendar(())


def _parse(row: dict[str, str], line: int) -> Event:
    try:
        day = dt.date.fromisoformat(row["date"])
        kind = row["kind"].strip()
        affects_raw = row["affects"].strip()
        label = row["label"].strip()
    except (KeyError, ValueError, AttributeError) as error:
        raise EventsError(f"events file line {line}: {error}") from error
    if kind not in KINDS:
        raise EventsError(f"events file line {line}: unknown kind {kind!r}")
    affects = None if affects_raw == "*" else frozenset(s.strip().upper() for s in affects_raw.split("|") if s.strip())
    return Event(day, kind, affects, label)


@lru_cache(maxsize=4)
def load_calendar(path: Path = EVENTS_FILE) -> Calendar:
    """Read the calendar. A missing file is an error: silently trading without the filter is worse."""
    if not path.exists():
        raise EventsError(f"{path} not found; build it with: uv run python scripts/build_events.py")
    with path.open(newline="") as handle:
        events = tuple(_parse(row, i + 2) for i, row in enumerate(csv.DictReader(handle)))
    return Calendar(events)


def bars_symbol(bars: pd.DataFrame) -> str | None:
    symbol = bars.attrs.get("symbol")
    return str(symbol).upper() if symbol else None


def gap_shock_days(bars: pd.DataFrame, lookback: int = 20, multiple: float = 2.0) -> frozenset[dt.date]:
    """News proxy: sessions whose opening gap exceeds `multiple` x the median gap of the prior `lookback` sessions."""
    daily = bars.groupby(bars.index.date).agg(open=("Open", "first"), close=("Close", "last"))
    gap = (daily["open"] / daily["close"].shift(1) - 1).abs()
    typical = gap.rolling(lookback, min_periods=lookback).median().shift(1)
    shocked = gap > multiple * typical
    return frozenset(day for day, hit in shocked.items() if hit)
