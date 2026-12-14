"""MAX-effect lottery avoidance in single stocks (idea 2026-12-10-am-g).

Source: Bali, Cakici & Whitelaw (JFE 2011), https://doi.org/10.1016/j.jfineco.2010.08.014
Long while the best daily return of the last 21 sessions is below its own trailing 252-session median and
the close is above the 100-day SMA. Simplification: per-name time series, not the paper's monthly sort.
EVENT FILTER: no new entry on the name's earnings session or a supply day; macro and gap days trade through.
"""

import numpy as np
import pandas as pd

from trader.strategies._morning_1210 import event_days
from trader.strategy import register


@register(
    "max_avoidance",
    source="https://doi.org/10.1016/j.jfineco.2010.08.014",
    timeframe="1d",
    edge="Lottery-seeking retail overpays for stocks with a recent extreme up day. Losers: lottery buyers. Breaks in "
    "meme/squeeze regimes.",
)
def max_avoidance(bars: pd.DataFrame) -> pd.Series:
    close = bars["Close"]
    top = close.pct_change().rolling(21).max()
    calm = (top < top.rolling(252).median()) & (close > close.rolling(100).mean())
    skip = event_days(bars, "earnings_amc", "earnings_bmo", "supply") if bars.attrs.get("symbol") else frozenset()
    blocked = np.array([d in skip for d in bars.index.date])
    out = np.zeros(len(bars))
    held = False
    for i, ok in enumerate(calm.to_numpy()):
        held = bool(ok) and (held or not blocked[i])
        out[i] = float(held)
    return pd.Series(out, index=bars.index)
