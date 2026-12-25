"""Opening Range Breakout, long-only.

Rules ported from https://github.com/jefrnc/strategy-orb15-momentum (MIT):
  - opening range = first 15 minutes of the regular session
  - enter long when a bar closes above the range high, morning only
  - stop at the range low, take profit at a multiple of the range height
  - one trade per day, flat before the close

Simplification vs the original: stop and target are checked on bar closes,
not intrabar, because the signal contract is one value per completed bar.
"""

import datetime as dt

import pandas as pd

from trader.strategies._calendar import intraday_flat_time
from trader.strategy import register

SESSION_OPEN = dt.time(9, 30)
OPENING_RANGE_MINUTES = 15
ENTRY_CUTOFF = dt.time(11, 30)  # no new entries at or after this bar start
EXIT_TIME = dt.time(15, 50)  # flat signal from this bar start onward
REWARD_MULTIPLE = 2.0


def _one_day(day: pd.DataFrame) -> list[float]:
    session_open = day.index[0].normalize() + pd.Timedelta(hours=SESSION_OPEN.hour, minutes=SESSION_OPEN.minute)
    range_end = session_open + pd.Timedelta(minutes=OPENING_RANGE_MINUTES)
    opening = day[day.index < range_end]
    targets = [0.0] * len(opening)
    if opening.empty:
        return [0.0] * len(day)

    range_high = float(opening["High"].max())
    range_low = float(opening["Low"].min())
    height = range_high - range_low
    exit_time = intraday_flat_time(day.index[0], 10)
    in_position = False
    traded = False
    take_profit = 0.0

    for ts, close in day.loc[day.index >= range_end, "Close"].items():
        bar_time = ts.time()
        if in_position:
            if close <= range_low or close >= take_profit or bar_time >= exit_time:
                in_position = False
        elif not traded and height > 0 and bar_time < ENTRY_CUTOFF and close > range_high:
            in_position = True
            traded = True
            take_profit = close + REWARD_MULTIPLE * height
        targets.append(1.0 if in_position else 0.0)
    return targets


@register("orb", source="https://github.com/jefrnc/strategy-orb15-momentum", timeframe="5m",
    edge="Behavioral: overnight news is digested in the opening range, and a break above it marks institutional buying that persists intraday. Fails when faster traders fade breakouts.",
)
def orb(bars: pd.DataFrame) -> pd.Series:
    values: list[float] = []
    for _, day in bars.groupby(bars.index.date, sort=True):
        values.extend(_one_day(day))
    return pd.Series(values, index=bars.index)
