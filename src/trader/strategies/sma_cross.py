"""Baseline: long while fast SMA is above slow SMA. Exists to sanity-check the pipeline."""

import pandas as pd

from trader.strategy import register

FAST = 10
SLOW = 30


@register("sma_cross", source="builtin", timeframe="1h",
    edge="None claimed. Trend-following baseline that exists to sanity-check the pipeline.",
)
def sma_cross(bars: pd.DataFrame) -> pd.Series:
    fast = bars["Close"].rolling(FAST).mean()
    slow = bars["Close"].rolling(SLOW).mean()
    return (fast > slow).astype(float)
