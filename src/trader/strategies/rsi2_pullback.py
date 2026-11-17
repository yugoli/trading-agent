"""RSI(2) pullback in an uptrend. Holds overnight.

Rules from Connors & Alvarez, "Short Term Trading Strategies That Work" (2008),
moved from daily bars to hourly bars:
  - only trade when price is above its 200-bar average
  - buy when 2-bar RSI drops below 10
  - sell when price closes above its 5-bar average
"""

import numpy as np
import pandas as pd

from trader.strategy import register

RSI_BARS = 2
RSI_ENTRY_BELOW = 10.0
TREND_BARS = 200
EXIT_BARS = 5


def _rsi(close: pd.Series, bars: int) -> pd.Series:
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / bars, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / bars, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


@register("rsi2_pullback", source="Connors & Alvarez 2008 (daily rules on hourly bars)", timeframe="1h",
    edge="Behavioral: short-term panic selling inside an uptrend overshoots and reverts within days. Fails when the uptrend itself is ending.",
)
def rsi2_pullback(bars: pd.DataFrame) -> pd.Series:
    close = bars["Close"]
    enter = ((close > close.rolling(TREND_BARS).mean()) & (_rsi(close, RSI_BARS) < RSI_ENTRY_BELOW)).to_numpy()
    leave = (close > close.rolling(EXIT_BARS).mean()).to_numpy()

    targets = np.zeros(len(bars))
    in_position = False
    for i in range(len(bars)):
        if in_position and leave[i]:
            in_position = False
        elif not in_position and enter[i]:
            in_position = True
        targets[i] = 1.0 if in_position else 0.0
    return pd.Series(targets, index=bars.index)
