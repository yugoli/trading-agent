"""Shared helpers for the 2026-12-10 morning ideas. All causal."""

import datetime as dt

import pandas as pd

from trader.events import bars_symbol, gap_shock_days, load_calendar
from trader.strategies._calendar import next_trading_day


def event_days(bars: pd.DataFrame, *kinds: str) -> frozenset[dt.date]:
    return load_calendar().days(frozenset(kinds), bars_symbol(bars))


def reaction_days(bars: pd.DataFrame) -> frozenset[dt.date]:
    """Sessions that open on the symbol's earnings news."""
    cal, sym = load_calendar(), bars_symbol(bars)
    after = {cal.next_session(d) for d in cal.days(frozenset({"earnings_amc"}), sym)}
    return cal.days(frozenset({"earnings_bmo"}), sym) | frozenset(after)


def gap_shocks(bars: pd.DataFrame) -> frozenset[dt.date]:
    return gap_shock_days(bars)


def eve_of(days: frozenset[dt.date]) -> frozenset[dt.date]:
    """Sessions immediately before each date."""
    out = set()
    for d in days:
        prev = d - dt.timedelta(days=1)
        while next_trading_day(pd.Timestamp(prev)).date() != d and (d - prev).days < 6:
            prev -= dt.timedelta(days=1)
        out.add(prev)
    return frozenset(out)
