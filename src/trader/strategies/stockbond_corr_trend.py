"""Stock-bond correlation regime trend filter (idea 2026-12-14-pm-c; AQR 2023 A Changing Stock-Bond Correlation).

Hold when close > 200d SMA; when the 63d correlation of daily returns vs TLT > +0.2, also require close >
50d SMA. No stop (trend exit). EVENT FILTER: no new entry on a news-proxy gap day; macro/earnings/supply:
trade through.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trader.strategies._daily import gap_shock_mask, ref_close, run_positions
from trader.strategy import register


def corr_targets(bars: pd.DataFrame, filtered: bool = True) -> pd.Series:
    tlt = ref_close(bars, "TLT")
    if tlt is None:
        return pd.Series(0.0, index=bars.index)
    close = bars["Close"]
    corr = close.pct_change().rolling(63).corr(tlt.pct_change())
    hold = (close > close.rolling(200).mean()) & ((corr <= 0.2) | (close > close.rolling(50).mean()))
    hold = hold.fillna(False).to_numpy()
    enter = hold & (~gap_shock_mask(bars) if filtered else True)
    out = run_positions(close.to_numpy(), enter, ~hold, None, None)
    return pd.Series(out, index=bars.index)


@register(
    "stockbond_corr_trend",
    source="https://www.aqr.com/Insights/Research/White-Papers/A-Changing-Stock-Bond-Correlation",
    timeframe="1d",
    edge="Regime: in positive stock-bond correlation (inflation) regimes, risk-parity/vol-target funds de-risk both legs and drawdowns deepen, so a tighter trend filter applies; in negative regimes dips are cushioned. Breaks when regimes flip inside the 63d window.",
)
def stockbond_corr_trend(bars: pd.DataFrame) -> pd.Series:
    return corr_targets(bars)
