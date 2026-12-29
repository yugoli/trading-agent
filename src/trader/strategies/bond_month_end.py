"""Month-end bond duration rebalancing & CEF DRIP compression, long-only.

Source: https://futures-algo-strategies.github.io/strategy-ledger/ (R005);
        Hartley & Schwarz / Etula et al. month-end bond index duration rebalancing.

Rules (1d bars, rth, collared RTH limit orders):
  - Entry: close of the 5th trading day before month-end (fills next open = T-4).
  - Exit: close of the last trading day of the month (fills next open = trading day 1 of new month).
  - Capacity moat: retail-dominated municipal & credit CEFs ($4M-$50M/day ADV) where forced
    month-end bond duration extension stacks with open-market monthly DRIP reinvestment.
  - EVENT FILTER: trade through FOMC/CPI/NFP/PCE (month-end duration & DRIP flows are
    calendar-forced regardless of macro prints); no post-hoc filters added.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache

import numpy as np
import pandas as pd

from trader.strategies._calendar import next_trading_day
from trader.strategy import register

WINDOW_TRADING_DAYS = 5


@lru_cache(maxsize=None)
def _trading_days_left_in_month(day: dt.date) -> int:
    """Count NYSE trading days strictly after `day` in the same calendar month (0 on last trading day)."""
    cur = next_trading_day(pd.Timestamp(day)).date()
    count = 0
    while cur.month == day.month:
        count += 1
        cur = next_trading_day(pd.Timestamp(cur)).date()
    return count


@register(
    "bond_month_end",
    source="https://futures-algo-strategies.github.io/strategy-ledger/ (R005)",
    timeframe="1d",
    edge="Forced flow + capacity moat: institutional bond index duration rebalancing at month-end "
    "stacks with open-market monthly DRIP buying on retail-dominated muni/credit CEFs ($4M-$50M ADV), "
    "compressing CEF discounts into the 1st-of-month pay date. Breaks if CEFs trade at sustained "
    "premiums (DRIP issues new shares at NAV instead of buying on market) or during severe credit/rate crashes.",
    limit_order=True,
    max_spread_bps=35.0,
)
def bond_month_end(bars: pd.DataFrame) -> pd.Series:
    dates = bars.index.date
    targets = np.zeros(len(bars), dtype=float)
    for i, day in enumerate(dates):
        left = _trading_days_left_in_month(day)
        if 1 <= left <= WINDOW_TRADING_DAYS:
            targets[i] = 1.0
    return pd.Series(targets, index=bars.index)
