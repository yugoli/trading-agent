"""Daily IBS reversion on macro ETFs (idea 2026-12-14-pm-d; Pagonidis 2013 NAAIM).

IBS = (C-L)/(H-L). Long when IBS < 0.15 and close < prior close; exit IBS > 0.75 or after 5 sessions;
stop -4%. EVENT FILTER: skip entry when the next session is CPI/PCE/FOMC/NFP and on news-proxy gap days;
earnings/supply: n/a / trade through.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trader.strategies._daily import gap_shock_mask, macro_days, next_session_hits, run_positions
from trader.strategy import register


def macro_ibs_targets(bars: pd.DataFrame, filtered: bool = True) -> pd.Series:
    close = bars["Close"]
    ibs = ((close - bars["Low"]) / (bars["High"] - bars["Low"]).replace(0, np.nan)).fillna(0.5)
    enter = ((ibs < 0.15) & (close < close.shift(1))).to_numpy().copy()
    if filtered:
        enter &= ~next_session_hits(bars, macro_days()) & ~gap_shock_mask(bars)
    out = run_positions(close.to_numpy(), enter, (ibs > 0.75).to_numpy(), 0.04, 5)
    return pd.Series(out, index=bars.index)


@register(
    "macro_ibs_daily",
    source="https://www.naaim.org/wp-content/uploads/2014/04/00V_Alexander_Pagonidis_The-IBS-Effect-Mean-Reversion-in-Equity-ETFs-1.pdf",
    timeframe="1d",
    edge="Liquidity provision: a close in the bottom of the daily range reflects price-insensitive end-of-day selling that reverts within days; applied to bond/commodity/credit ETFs. Breaks in trending crashes.",
)
def macro_ibs_daily(bars: pd.DataFrame) -> pd.Series:
    return macro_ibs_targets(bars)
