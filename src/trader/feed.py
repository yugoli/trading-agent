"""Live minute-bar bookkeeping: spot holes the stream left and backfill them from history.

Alpaca's websocket does not replay bars missed while it reconnects. A hole inside a 5m bucket
silently changes that bucket's high, low and volume, so every new stream bar is checked against
the previous one and any regular-session minutes in between are fetched over REST.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from trader.data import SESSION_START

log = logging.getLogger("trader.feed")

ONE_MINUTE = pd.Timedelta("1min")


@dataclass(frozen=True)
class GapFill:
    symbol: str
    missing: int  # minutes absent between the previous bar and the new one
    filled: int  # how many of those the backfill recovered
    fetch_failed: bool = field(default=False, compare=False)  # True when the REST backfill itself errored

    @property
    def unfilled(self) -> int:
        return self.missing - self.filled

    @property
    def likely_iex_empty(self) -> bool:
        """A single missing minute that REST history also lacks is normally a zero-trade IEX minute."""
        return self.missing == 1 and self.filled == 0 and not self.fetch_failed


def _session_open(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.normalize() + pd.Timedelta(hours=SESSION_START.hour, minutes=SESSION_START.minute)


def _window_floor(last: pd.Timestamp | None, new: pd.Timestamp) -> pd.Timestamp:
    """Exclusive lower bound of the minutes that should exist before `new` on its own day."""
    if last is None or last.normalize() != new.normalize():
        return _session_open(new) - ONE_MINUTE
    return last


def missing_minutes(last: pd.Timestamp | None, new: pd.Timestamp) -> int:
    """Regular-session minutes strictly between the previous bar and `new`, on `new`'s day."""
    gap = (new - _window_floor(last, new)) / ONE_MINUTE - 1
    return max(0, int(gap))


def merge_minutes(existing: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    """Union of two minute frames, sorted. Existing rows win where both have a minute."""
    extra = fresh[~fresh.index.isin(existing.index)]
    return pd.concat([existing, extra]).sort_index()


def ingest(
    symbol: str, history: pd.DataFrame, row: pd.DataFrame, fetch: Callable[[], pd.DataFrame]
) -> tuple[pd.DataFrame, GapFill | None]:
    """Append one stream bar; if minutes are missing before it, backfill them via `fetch`.

    Returns the new frame and a GapFill when a hole was seen (None when the feed was contiguous).
    A failed fetch is logged and reported as filled=0; the new bar is kept either way.
    """
    last = history.index[-1] if len(history) else None
    new = row.index[0]
    combined = merge_minutes(history, row)
    missing = missing_minutes(last, new)
    if missing == 0:
        return combined, None
    try:
        fresh = fetch()
    except Exception as error:  # REST is an external boundary; any failure means "not filled"
        log.warning("backfill failed for %s (%d minutes missing): %r", symbol, missing, error)
        return combined, GapFill(symbol, missing, 0, fetch_failed=True)
    floor = _window_floor(last, new)
    window = fresh[(fresh.index > floor) & (fresh.index < new)]
    merged = merge_minutes(combined, window)
    return merged, GapFill(symbol, missing, len(merged) - len(combined))
