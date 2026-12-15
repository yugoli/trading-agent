"""Shared helpers for daily (1d) swing strategies: reference-symbol closes, event sets, a stop/time-stop state machine.

All helpers are causal: values at bar t use bars up to and including t (reference closes are aligned by
session date, so a daily reference close on day d is known at the close of day d).
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from typing import Callable

import numpy as np
import pandas as pd

from trader.events import Calendar, bars_symbol, gap_shock_days, load_calendar

MACRO_KINDS = frozenset({"cpi", "pce", "fomc", "nfp"})
EARNINGS_KINDS = frozenset({"earnings_amc", "earnings_bmo"})


def session_dates(index: pd.DatetimeIndex) -> list[dt.date]:
    if index.tz is not None:
        index = index.tz_convert("America/New_York")
    return list(index.date)


@lru_cache(maxsize=32)
def _ref_daily(symbol: str, days: int) -> pd.Series:
    from trader.data import load_bars

    ref = load_bars(symbol, "1d", days)
    return pd.Series(ref["Close"].to_numpy(), index=session_dates(ref.index))


def ref_close(bars: pd.DataFrame, symbol: str) -> pd.Series | None:
    """Reference symbol's daily close aligned to `bars` by session date (ffill), or None without a symbol (unit tests)."""
    if bars_symbol(bars) is None or len(bars) == 0:
        return None
    dates = session_dates(bars.index)
    span = (dt.date.today() - dates[0]).days + 30
    days = int(min(max(span, 400), 3500) // 100 * 100 + 100)  # bucketed for the cache
    ref = _ref_daily(symbol.upper(), days)
    ref = ref[~ref.index.duplicated(keep="last")]
    return pd.Series(ref.reindex(dates, method=None).to_numpy(), index=bars.index).ffill()


@lru_cache(maxsize=1)
def calendar() -> Calendar | None:
    try:
        return load_calendar()
    except Exception:  # missing events file in a bare checkout -> no filter
        return None


def next_session_hits(bars: pd.DataFrame, days: frozenset[dt.date]) -> np.ndarray:
    """True at bar t if the NEXT session (where an entry signalled at t would fill) is in `days`."""
    cal = calendar()
    dates = session_dates(bars.index)
    if cal is None:
        return np.zeros(len(bars), dtype=bool)
    return np.array([cal.next_session(d) in days for d in dates], dtype=bool)


def within_sessions(bars: pd.DataFrame, days: frozenset[dt.date], ahead: int) -> np.ndarray:
    """True at bar t if any of the next `ahead` weekdays (calendar approximation) is in `days`. Dates are scheduled in advance."""
    dates = session_dates(bars.index)
    out = np.zeros(len(bars), dtype=bool)
    if not days:
        return out
    for i, d in enumerate(dates):
        k, step = 0, d
        while k < ahead:
            step = step + dt.timedelta(days=1)
            if step.weekday() < 5:
                k += 1
                if step in days:
                    out[i] = True
                    break
    return out


def macro_days() -> frozenset[dt.date]:
    cal = calendar()
    return cal.days(MACRO_KINDS, None) if cal else frozenset()


def earnings_days(bars: pd.DataFrame) -> frozenset[dt.date]:
    cal = calendar()
    sym = bars_symbol(bars)
    if cal is None or sym is None:
        return frozenset()
    return frozenset(e.day for e in cal.matching(EARNINGS_KINDS, sym) if e.affects and sym in e.affects)


def gap_shock_mask(bars: pd.DataFrame) -> np.ndarray:
    shocked = gap_shock_days(bars)
    return np.array([d in shocked for d in session_dates(bars.index)], dtype=bool)


def run_positions(
    close: np.ndarray,
    enter: np.ndarray,
    leave: np.ndarray,
    stop_pct: float | None,
    max_hold: int | None,
    stop_level: Callable[[int], float] | None = None,
    min_hold_for_leave: int = 0,
) -> np.ndarray:
    """Long-only 0/1 state machine. Entry reference = signal-bar close; stop on a close below it by stop_pct
    (or below stop_level(entry_idx) when given); time stop after max_hold bars."""
    out = np.zeros(len(close), dtype=float)
    in_pos, entry_i, ref, stop = False, -1, 0.0, -np.inf
    for i in range(len(close)):
        if in_pos:
            held = i - entry_i
            hit_stop = close[i] < stop
            timed = max_hold is not None and held >= max_hold
            if hit_stop or timed or (leave[i] and held >= min_hold_for_leave):
                in_pos = False
        elif enter[i]:
            in_pos, entry_i, ref = True, i, close[i]
            stop = stop_level(i) if stop_level is not None else (ref * (1 - stop_pct) if stop_pct else -np.inf)
        out[i] = 1.0 if in_pos else 0.0
    return out
