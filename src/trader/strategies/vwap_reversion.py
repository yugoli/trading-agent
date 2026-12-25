"""VWAP band mean reversion, long side only.

Rules adapted from https://github.com/The-Pranay-Pandey/vwap-mean-reversion (MIT),
which tested them on EUR/USD 5-minute bars:
  - session VWAP with a lower band 2 standard deviations below it
  - enter when price touched the lower band within the last 2 bars, has closed back
    above it, and the higher-timeframe trend (4-hour change) is up
  - stop one ATR below the entry bar's low, target at twice that risk
  - no entries in the first 4 bars of the session or late in the day; flat before the close

Dropped from the original: the short side, the volume-fade filter and the loss-streak pause.
"""

import datetime as dt

import numpy as np
import pandas as pd

from trader.strategies._intraday import at_or_after, at_or_after_flat, bar_number, day_codes, session_dates, session_vwap
from trader.strategy import register

BAND_WIDTH = 2.0
BAND_MIN_BARS = 6
TOUCH_WINDOW_BARS = 2
TREND_BARS = 48  # 4 hours of 5-minute bars
ATR_BARS = 14
REWARD_MULTIPLE = 2.0
SKIP_FIRST_BARS = 4
LAST_ENTRY = dt.time(15, 0)


def _lagged_atr(bars: pd.DataFrame) -> pd.Series:
    prior_close = bars["Close"].shift(1)
    true_range = pd.concat(
        [bars["High"] - bars["Low"], (bars["High"] - prior_close).abs(), (bars["Low"] - prior_close).abs()], axis=1
    ).max(axis=1)
    return true_range.rolling(ATR_BARS).mean().shift(1)


@register("vwap_reversion", source="https://github.com/The-Pranay-Pandey/vwap-mean-reversion", timeframe="5m",
    edge="Liquidity provision: institutions benchmark to VWAP, so stretched prices get pulled back when the broader trend is up. Fails in trending sell-offs.",
)
def vwap_reversion(bars: pd.DataFrame) -> pd.Series:
    vwap = session_vwap(bars)
    deviation = bars["Close"] - vwap
    spread = deviation.groupby(session_dates(bars)).transform(lambda day: day.expanding(BAND_MIN_BARS).std())
    lower = vwap - BAND_WIDTH * spread
    touched = (bars["Low"] <= lower).rolling(TOUCH_WINDOW_BARS).max().fillna(0).astype(bool)
    trend_up = bars["Close"] > bars["Close"].shift(TREND_BARS)
    setup = (
        touched
        & trend_up
        & (bars["Close"] > lower)
        & (bar_number(bars) >= SKIP_FIRST_BARS)
        & ~at_or_after(bars, LAST_ENTRY)
    ).to_numpy()

    close = bars["Close"].to_numpy()
    low = bars["Low"].to_numpy()
    atr = _lagged_atr(bars).to_numpy()
    days = day_codes(bars)
    closing = at_or_after_flat(bars)

    targets = np.zeros(len(bars))
    in_position = False
    stop = take_profit = 0.0
    for i in range(len(bars)):
        if i > 0 and days[i] != days[i - 1]:
            in_position = False
        if in_position:
            if close[i] <= stop or close[i] >= take_profit or closing[i]:
                in_position = False
        elif setup[i] and not np.isnan(atr[i]):
            stop = low[i] - atr[i]
            take_profit = close[i] + REWARD_MULTIPLE * (close[i] - stop)
            in_position = True
        targets[i] = 1.0 if in_position else 0.0
    return pd.Series(targets, index=bars.index)
