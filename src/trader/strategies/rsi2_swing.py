"""Daily RSI(2) mean-reversion swing with 10-session time stop (long-only, holds overnight).

Rules from Connors & Alvarez (2008) / Kailua rsi2-swing (daily bars, validated on QQQ):
  - trend filter : close > 200-day SMA (only buy sharp dips inside an uptrend)
  - entry        : 2-period Wilder RSI < 10
  - exit         : close > 5-day SMA OR held >= 10 trading sessions (whichever comes first)
  - no stop-loss (historical stops cut expectancy on short-term index mean reversion)

Simplification vs Kailua's MOC execution: trading-agent evaluates completed daily bars and fills
at next bar open (conservative; Kailua reported Sharpe 0.48 next-open vs 0.55 MOC on QQQ 2001-2026).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trader.strategy import register

RSI_BARS = 2
RSI_ENTRY_BELOW = 10.0
TREND_BARS = 200
EXIT_BARS = 5
MAX_HOLD_SESSIONS = 10


def _wilder_rsi(close: pd.Series, bars: int = RSI_BARS) -> pd.Series:
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1.0 / bars, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1.0 / bars, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    # Zero down moves -> RSI 100 (never a buy); avoids division-by-zero NaNs on flat/up runs.
    return out.where(loss != 0.0, 100.0)


@register(
    "rsi2_swing",
    source="Connors & Alvarez 2008 / Kailua rsi2-swing (daily QQQ, 10-session time stop)",
    timeframe="1d",
    edge="Behavioral: short-term panic dips inside a primary uptrend overshoot and revert within days; low (-0.20) correlation to intraday breakout sleeves.",
)
def rsi2_swing(bars: pd.DataFrame) -> pd.Series:
    close = bars["Close"]
    trend_sma = close.rolling(TREND_BARS).mean()
    exit_sma = close.rolling(EXIT_BARS).mean()
    rsi2 = _wilder_rsi(close, RSI_BARS)

    enter = ((close > trend_sma) & (rsi2 < RSI_ENTRY_BELOW)).fillna(False).to_numpy()
    leave = (close > exit_sma).fillna(False).to_numpy()

    targets = np.zeros(len(bars), dtype=float)
    in_position = False
    entry_idx = -1
    for i in range(len(bars)):
        if in_position:
            if leave[i] or (i - entry_idx) >= MAX_HOLD_SESSIONS:
                in_position = False
                entry_idx = -1
        elif enter[i]:
            in_position = True
            entry_idx = i
        targets[i] = 1.0 if in_position else 0.0
    return pd.Series(targets, index=bars.index)
