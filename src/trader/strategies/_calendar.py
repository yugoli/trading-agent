"""NYSE full-day closures, close enough for backtests: weekends plus the exchange's holiday rules.

Federal holidays the exchange ignores (Columbus Day, Veterans Day) are left out. Rare one-off
closures (national days of mourning, storms) are not modelled.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)


class NYSEHolidayCalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


@lru_cache(maxsize=None)
def _holidays(year: int) -> frozenset[pd.Timestamp]:
    dates = NYSEHolidayCalendar().holidays(start=f"{year - 1}-12-01", end=f"{year + 1}-01-31")
    return frozenset(pd.Timestamp(d) for d in dates)


def is_trading_day(day: pd.Timestamp) -> bool:
    day = pd.Timestamp(day).tz_localize(None).normalize() if pd.Timestamp(day).tzinfo else pd.Timestamp(day).normalize()
    return day.weekday() < 5 and day not in _holidays(day.year)


def next_trading_day(day: pd.Timestamp) -> pd.Timestamp:
    """First trading day strictly after `day` (naive date)."""
    day = pd.Timestamp(day).tz_localize(None).normalize() if pd.Timestamp(day).tzinfo else pd.Timestamp(day).normalize()
    candidate = day + pd.Timedelta(days=1)
    while not is_trading_day(candidate):
        candidate += pd.Timedelta(days=1)
    return candidate


def is_half_day(day: pd.Timestamp) -> bool:
    """True on standard NYSE 13:00 ET early-close days (July 3, Black Friday, Christmas Eve)."""
    d = pd.Timestamp(day).tz_localize(None).normalize() if pd.Timestamp(day).tzinfo else pd.Timestamp(day).normalize()
    if not is_trading_day(d):
        return False
    # July 3 (skipped automatically if observed July 4 holiday since is_trading_day is False)
    if d.month == 7 and d.day == 3:
        return True
    # Black Friday: Friday after 4th Thursday in November (Nov 23..29)
    if d.month == 11 and d.weekday() == 4 and 23 <= d.day <= 29:
        return True
    # Christmas Eve
    if d.month == 12 and d.day == 24:
        return True
    return False


def rth_close_time(day: pd.Timestamp) -> dt.time:
    """Regular-session close time in ET (13:00 on NYSE half days, else 16:00)."""
    return dt.time(13, 0) if is_half_day(day) else dt.time(16, 0)


def intraday_flat_time(day: pd.Timestamp, minutes_before_close: int = 10) -> dt.time:
    """Clock time `minutes_before_close` prior to that day's RTH close."""
    close_t = rth_close_time(day)
    total_min = close_t.hour * 60 + close_t.minute - minutes_before_close
    return dt.time(total_min // 60, total_min % 60)
