"""Tug-of-war: stocks that earn their return intraday keep doing so (idea 2026-12-10-am-d).

Source: Lou, Polk & Skouras (JFE 2019), https://personal.lse.ac.uk/polk/research/TugOfWar.pdf
t-stat of the last 20 sessions' returns (first 30m close to the close of the 15:00 bar) > 1.5 -> long from
10:00 to 15:30, stop 2% on 30m closes. Simplification: time-series per name, not the paper's monthly sort.
EVENT FILTER: skip CPI, FOMC, supply, half days, earnings reaction days and gap-shock days.
"""

import datetime as dt

import numpy as np
import pandas as pd

from trader.strategies._intraday import bar_number, day_codes
from trader.strategies._morning_1210 import event_days, gap_shocks, reaction_days
from trader.strategy import register

LOOKBACK = 20
MIN_T = 1.5
STOP = 0.02
FLAT = dt.time(15, 0)  # this 30m bar closes 15:30, so the exit fills at 15:30


@register(
    "tug_of_war",
    source="https://personal.lse.ac.uk/polk/research/TugOfWar.pdf",
    timeframe="30m",
    edge="Intraday and overnight clienteles persist, so intraday winners keep winning intraday. Losers: overnight retail "
    "bidders. Breaks when the clientele flips or daily costs exceed the drift.",
)
def tug_of_war(bars: pd.DataFrame) -> pd.Series:
    skip = event_days(bars, "cpi", "fomc", "supply", "halfday") | reaction_days(bars) | gap_shocks(bars)
    num = bar_number(bars)
    dates_idx = bars.index.normalize()
    times = bars.index.time
    first = bars["Close"].where(num == 0).groupby(dates_idx).first()
    last = bars["Close"].where(np.array([t <= FLAT for t in times])).groupby(dates_idx).last()
    ret = last / first - 1
    roll = ret.rolling(LOOKBACK, min_periods=LOOKBACK)
    t_stat = (roll.mean() / roll.std() * np.sqrt(LOOKBACK)).shift(1)  # prior sessions only
    signal = pd.Series(dates_idx.map(t_stat), index=bars.index, dtype=float).to_numpy()
    close, days, dates = bars["Close"].to_numpy(), day_codes(bars), bars.index.date
    out = np.zeros(len(bars))
    held, entry = False, 0.0
    for i in range(len(bars)):
        if i and days[i] != days[i - 1]:
            held = False
        if held and (times[i] >= FLAT or close[i] <= entry * (1 - STOP)):
            held = False
        elif num[i] == 0 and times[i] < FLAT and signal[i] > MIN_T and dates[i] not in skip:
            held, entry = True, close[i]
        out[i] = float(held)
    return pd.Series(out, index=bars.index)
