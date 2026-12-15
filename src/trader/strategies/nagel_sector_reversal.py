"""Volatility-conditioned sector reversal (idea 2026-12-14-pm-l; Nagel 2012 RFS, Evaporating Liquidity).

Long when 5-day return < -5% AND SPY 20d realized vol > 70th pct of its trailing 252 days AND close > 0.9 x
200d SMA. Hold 5 sessions, stop -6%. EVENT FILTER: skip entry if the ETF's mapped earnings (events.csv
`affects`) fall within the next 2 sessions; macro/supply/news-proxy: trade through.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trader.strategies._daily import earnings_days, ref_close, run_positions, within_sessions
from trader.strategy import register


def nagel_targets(bars: pd.DataFrame, filtered: bool = True) -> pd.Series:
    spy = ref_close(bars, "SPY")
    if spy is None:
        return pd.Series(0.0, index=bars.index)
    close = bars["Close"]
    rv = np.log(spy).diff().rolling(20).std()
    hi_vol = rv > rv.rolling(252, min_periods=126).quantile(0.70)
    enter = (close.pct_change(5) < -0.05) & hi_vol & (close > 0.9 * close.rolling(200).mean())
    enter = enter.fillna(False).to_numpy().copy()
    if filtered:
        enter &= ~within_sessions(bars, earnings_days(bars), 2)
    out = run_positions(close.to_numpy(), enter, np.zeros(len(bars), bool), 0.06, 5)
    return pd.Series(out, index=bars.index)


@register(
    "nagel_sector_reversal",
    source="https://doi.org/10.1093/rfs/hhr093 (Nagel 2012 RFS)",
    timeframe="1d",
    edge="Liquidity provision: short-term reversal pays most when volatility is high and market makers withdraw; buying sector ETFs' 5-day losers only in high-vol regimes earns that premium from forced sellers. Breaks in crash continuation.",
)
def nagel_sector_reversal(bars: pd.DataFrame) -> pd.Series:
    return nagel_targets(bars)
