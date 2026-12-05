"""Turn-of-the-month institutional cash-flow effect, long-only (idea 2026-12-03-b).

Source: Lakonishok & Smidt (RFS 1988); McConnell & Xu (FAJ 2008).
Rules (1d bars):
  - Entry: close of the last trading day of the month (fills next open = trading day 1 of new month).
  - Exit: close of the 3rd trading day of the new month (fills day 4 open).
  - EVENT FILTER: trade through macro/FOMC/earnings; skip entry on mega-supply days.
Simplification vs proposal: uses 1d bars instead of 5m/1h so 7-10 years of history can be evaluated
with sufficient out-of-sample trade counts.
"""

import datetime as dt

import numpy as np
import pandas as pd

from trader.events import bars_symbol, load_calendar
from trader.strategies._calendar import is_trading_day, next_trading_day
from trader.strategy import register


def _trading_day_of_month(day: dt.date) -> int:
    """1-based trading-day index of `day` within its calendar month (causal NYSE calendar)."""
    cur = dt.date(day.year, day.month, 1)
    count = 0
    while cur <= day:
        if is_trading_day(pd.Timestamp(cur)):
            count += 1
        cur += dt.timedelta(days=1)
    return count


def _is_last_trading_day(day: dt.date) -> bool:
    return next_trading_day(pd.Timestamp(day)).month != day.month


@register(
    "turn_of_month",
    source="https://www.quantconnect.com/learning/articles/investment-strategy-library/turn-of-the-month-in-equity-indexes",
    timeframe="1d",
    edge="Flow: payroll, 401k, pension, and dividend reinvestment cash arrives at month-turn and buys index exposure price-insensitively. Fails if front-run earlier or during crash outflows.",
)
def turn_of_month(bars: pd.DataFrame) -> pd.Series:
    cal = load_calendar()
    supply = cal.days(frozenset({"supply"}), bars_symbol(bars))
    dates = bars.index.date
    targets = np.zeros(len(bars))
    in_pos = False
    for i, day in enumerate(dates):
        if _is_last_trading_day(day):
            in_pos = day not in supply
        elif in_pos and _trading_day_of_month(day) >= 3:
            in_pos = False
        targets[i] = 1.0 if in_pos else 0.0
    return pd.Series(targets, index=bars.index)
