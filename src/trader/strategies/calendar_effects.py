"""Calendar strategies on 5m bars. Both use the fill rule (signal at a bar's close, fill at the
next bar's open) to trade as close to the session open and close as the bars allow.

overnight_hold: buy at the close, sell at the next open.
  Signal +1 on the 15:50 bar only -> buy fills at 15:55; signal 0 on the 15:55 bar -> sell fills
  at the next session's 9:30 open. Holds over weekends and holidays. Half days (no 15:50 bar) skipped.
  Source: Cooper, Cliff & Gulen (2008); Lou, Polk & Skouras (2019) "A tug of war".

monday_intraday: Mondays only, buy at the open, sell before the close.
  Signal +1 on the last bar of the session before a Monday session -> buy fills at Monday 9:30.
  Hold until the 15:50 bar -> sell fills at 15:55. A Monday holiday means no trade that week.
"""

import datetime as dt

import numpy as np
import pandas as pd

from trader.strategies._calendar import intraday_flat_time, is_half_day, next_trading_day
from trader.strategy import register

ENTRY_BAR = dt.time(15, 50)  # overnight: last bar whose next open is still inside the session
MONDAY = 0
MONDAY_EXIT_BAR = dt.time(15, 50)
CLOSING_BAR = dt.time(15, 55)  # by clock, not "last bar in the data", which would peek ahead


def _times(bars: pd.DataFrame) -> np.ndarray:
    return np.array(bars.index.time)


@register(
    "overnight_hold",
    source="Cooper, Cliff & Gulen (2008); Lou, Polk & Skouras (2019) overnight vs intraday returns",
    timeframe="5m",
    edge="Risk premium + clientele: holders are paid for unhedgeable overnight news risk, and institutions buy "
    "into the close while retail buys at the open, lifting opens. Breaks when daily round-trip costs exceed the "
    "premium, or in gap-down regimes.",
)
def overnight_hold(bars: pd.DataFrame) -> pd.Series:
    return pd.Series((_times(bars) == ENTRY_BAR).astype(float), index=bars.index)


@register(
    "monday_intraday",
    source="weekday seasonality test (owner request); no single source",
    timeframe="5m",
    edge="Behavioral, weak: weekend news and retail order flow get absorbed on Monday's session. The literature "
    "mostly finds Mondays WEAKER (the 'Monday effect'), so this is a test, not a claimed edge.",
)
def monday_intraday(bars: pd.DataFrame) -> pd.Series:
    dates = bars.index.normalize()
    times = _times(bars)
    exit_by_day = {d: intraday_flat_time(pd.Timestamp(d), 10) for d in set(dates.date)}
    close_by_day = {d: (dt.time(12, 55) if is_half_day(pd.Timestamp(d)) else CLOSING_BAR) for d in set(dates.date)}
    targets = np.zeros(len(bars))
    for i, (day, now) in enumerate(zip(dates, times)):
        d = day.date()
        if day.weekday() == MONDAY and now < exit_by_day[d]:
            targets[i] = 1.0
        elif now == close_by_day[d] and next_trading_day(day).weekday() == MONDAY:
            targets[i] = 1.0  # decided at the close, fills at Monday's open
    return pd.Series(targets, index=bars.index)
