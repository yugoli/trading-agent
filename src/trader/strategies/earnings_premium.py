"""Earnings-announcement premium, held through the print (idea 2026-12-10-am-i).

Source: Barber, De George, Lehavy & Trueman (JFE 2013), https://doi.org/10.1016/j.jfineco.2012.10.006
After-close reporter on D: hold D's open to D+2's open. Pre-market reporter on D: hold D-1's open to D+1's
open. Orders fill at the next open, so the signal turns on one session before the first held session.
Caveat: events.csv has actual dates, from 2022 only; a rescheduled date would not have been known in advance.
EVENT FILTER: earnings are the signal; macro, supply and gap days trade through.
"""

import datetime as dt

import pandas as pd

from trader.events import bars_symbol, load_calendar
from trader.strategies._morning_1210 import eve_of
from trader.strategy import register


@register(
    "earnings_premium",
    source="https://doi.org/10.1016/j.jfineco.2012.10.006",
    timeframe="1d",
    edge="Announcing firms pay holders for bearing announcement risk. Losers: holders who de-risk before prints. Breaks "
    "in guidance-cut seasons; gap risk cannot be stopped.",
)
def earnings_premium(bars: pd.DataFrame) -> pd.Series:
    sym = bars_symbol(bars)
    if sym is None:  # no symbol, no earnings calendar of its own
        return pd.Series(0.0, index=bars.index)
    cal = load_calendar()
    on: set[dt.date] = set()
    amc = cal.days(frozenset({"earnings_amc"}), sym)
    on |= eve_of(amc) | amc  # signal on D-1 and D closes -> held D open to D+2 open
    bmo = cal.days(frozenset({"earnings_bmo"}), sym)
    eve = eve_of(bmo)
    on |= eve_of(eve) | eve  # held D-1 open to D+1 open
    return pd.Series([1.0 if d in on else 0.0 for d in bars.index.date], index=bars.index)
