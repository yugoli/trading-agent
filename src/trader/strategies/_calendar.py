"""NYSE full-day closures, close enough for backtests: weekends plus the exchange's holiday rules.

Federal holidays the exchange ignores (Columbus Day, Veterans Day) are left out. Rare one-off
closures (national days of mourning, storms) are not modelled.
"""

from __future__ import annotations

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
