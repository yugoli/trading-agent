"""Overnight-loser intraday reversal in single stocks (idea 2026-12-10-am-c).

Source: Della Corte, Kosowski & Wang, via https://www.cxoadvisory.com/technical-trading/overnightintraday-return-reversal-trading/
Gap <= -1.5x the trailing 20-day std of overnight returns -> buy after the first 5m bar, out by 15:55,
stop 2%. Simplification: the paper ranks stocks cross-sectionally; here each name uses its own threshold.
EVENT FILTER: skip CPI, supply, half days and the name's earnings reaction day; gap days trade through.
"""

import numpy as np
import pandas as pd

from trader.strategies._intraday import FLAT_FROM, bar_number, day_codes, previous_close, session_open
from trader.strategies._morning_1210 import event_days, reaction_days
from trader.strategy import register

LOOKBACK = 20
STD_MULT = 1.5
STOP = 0.02


@register(
    "overnight_loser",
    source="https://www.cxoadvisory.com/technical-trading/overnightintraday-return-reversal-trading/",
    timeframe="5m",
    edge="Thin overnight books overshoot and day-session liquidity providers are paid to absorb it. Losers: impatient "
    "overnight sellers. Breaks on real news.",
)
def overnight_loser(bars: pd.DataFrame) -> pd.Series:
    skip = event_days(bars, "cpi", "supply", "halfday") | reaction_days(bars)
    gap = session_open(bars) / previous_close(bars) - 1
    daily = gap.groupby(bars.index.normalize()).first()
    limit = -STD_MULT * daily.rolling(LOOKBACK, min_periods=LOOKBACK).std().shift(1)
    limits = pd.Series(bars.index.normalize().map(limit), index=bars.index, dtype=float).to_numpy()
    gaps, close = gap.to_numpy(), bars["Close"].to_numpy()
    num, days, times, dates = bar_number(bars), day_codes(bars), bars.index.time, bars.index.date
    out = np.zeros(len(bars))
    held, entry = False, 0.0
    for i in range(len(bars)):
        if i and days[i] != days[i - 1]:
            held = False
        if held and (times[i] >= FLAT_FROM or close[i] <= entry * (1 - STOP)):
            held = False
        elif num[i] == 0 and gaps[i] <= limits[i] and dates[i] not in skip:
            held, entry = True, close[i]
        out[i] = float(held)
    return pd.Series(out, index=bars.index)
