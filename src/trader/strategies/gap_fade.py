"""Gap-down fade: buy a moderate opening gap down, sell when the gap fills.

Generic textbook gap-fill rule, not taken from a single repo:
  - session opens 0.3% to 2% below the prior close -> buy on the first bar
  - sell when price closes back at the prior close (gap filled)
  - stop when price falls a further gap's worth below the open
  - time stop at noon; one trade per day
"""

import datetime as dt

import numpy as np
import pandas as pd

from trader.strategies._intraday import at_or_after, bar_number, previous_close, session_open
from trader.strategy import register

MIN_GAP = 0.003
MAX_GAP = 0.02
TIME_STOP = dt.time(12, 0)


@register("gap_fade", source="generic gap-fill rule (no single repo)", timeframe="5m",
    edge="Behavioral: moderate overnight gaps on thin liquidity overreact and fill once the regular session opens. Fails on gaps driven by real news.",
)
def gap_fade(bars: pd.DataFrame) -> pd.Series:
    day_open = session_open(bars)
    fill_level = previous_close(bars)
    gap = day_open / fill_level - 1
    qualifies = ((gap <= -MIN_GAP) & (gap >= -MAX_GAP)).to_numpy()
    stop = (day_open * (1 + gap)).to_numpy()
    fill = fill_level.to_numpy()

    close = bars["Close"].to_numpy()
    first_bar = bar_number(bars) == 0
    timed_out = at_or_after(bars, TIME_STOP)

    targets = np.zeros(len(bars))
    in_position = False
    for i in range(len(bars)):
        if first_bar[i]:
            in_position = bool(qualifies[i])
        if in_position and (close[i] >= fill[i] or close[i] <= stop[i] or timed_out[i]):
            in_position = False
        targets[i] = 1.0 if in_position else 0.0
    return pd.Series(targets, index=bars.index)
