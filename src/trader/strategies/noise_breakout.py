"""Intraday momentum via "noise area" breakout, long side only.

Rules from Zarattini, Aziz & Barbon (2025), "Beat the Market: An Effective Intraday
Momentum Strategy for S&P500 ETF (SPY)", as replicated in
https://github.com/PazSheimy/spy-intraday-momentum-oos (MIT):
  - noise(time of day) = average |move from the session open| at that time over the prior 14 sessions
  - upper bound = max(today's open, yesterday's close) * (1 + noise)
  - decide only on half-hour marks: go long when price closes above the upper bound
  - hold while price stays above max(upper bound, session VWAP); flat before the close

Dropped from the original: the short side, volatility-targeted sizing and leverage.
"""

import numpy as np
import pandas as pd

from trader.strategies._intraday import (
    FLAT_FROM,
    at_or_after,
    day_codes,
    previous_close,
    session_open,
    session_vwap,
)
from trader.strategy import register

LOOKBACK_SESSIONS = 14
DECISION_EVERY_MINUTES = 30
BAR_MINUTES = 5


@register("noise_breakout", source="https://github.com/PazSheimy/spy-intraday-momentum-oos", timeframe="5m",
    edge="Flow: a move beyond a normal day's noise forces dealer hedging and trend chasing into the close. Published in 2024 and reported to have decayed since.",
)
def noise_breakout(bars: pd.DataFrame) -> pd.Series:
    day_open = session_open(bars)
    move = (bars["Close"] / day_open - 1).abs()
    noise = move.groupby(bars.index.time).transform(
        lambda same_time: same_time.rolling(LOOKBACK_SESSIONS).mean().shift(1)
    )
    upper = (np.maximum(day_open, previous_close(bars)) * (1 + noise)).to_numpy()
    floor = np.fmax(upper, session_vwap(bars).to_numpy())

    close = bars["Close"].to_numpy()
    days = day_codes(bars)
    closing = at_or_after(bars, FLAT_FROM)
    decision = (bars.index.minute + BAR_MINUTES) % DECISION_EVERY_MINUTES == 0

    targets = np.zeros(len(bars))
    in_position = False
    for i in range(len(bars)):
        if i > 0 and days[i] != days[i - 1]:
            in_position = False
        if closing[i]:
            in_position = False
        elif decision[i]:
            in_position = bool(close[i] > floor[i]) if in_position else bool(close[i] > upper[i])
        targets[i] = 1.0 if in_position else 0.0
    return pd.Series(targets, index=bars.index)
