"""Post-London-PM-fix gold rebound (idea 2026-12-10-am-e).

Source: https://www.lbma.org.uk/alchemist/issue-73/has-there-been-a-decade-of-london-pm-gold-fixing-manipulation
Down >= 0.15% from the US open at 10:05 -> buy; exit 11:30, +1.0% or -0.5%. The source reports fix-time
drops only; the rebound is our inference. Weeks when US/UK clocks differ (fix at 11:00 ET) are not removed.
EVENT FILTER: skip CPI, NFP, FOMC, half days and gap-shock days.
"""

import datetime as dt

import numpy as np
import pandas as pd

from trader.strategies._intraday import day_codes, session_open
from trader.strategies._morning_1210 import event_days, gap_shocks
from trader.strategy import register

DROP = -0.0015
ENTRY = dt.time(10, 0)
EXIT = dt.time(11, 25)
TARGET = 0.01
STOP = 0.005


@register(
    "gold_fix_rebound",
    source="https://www.lbma.org.uk/alchemist/issue-73/has-there-been-a-decade-of-london-pm-gold-fixing-manipulation",
    timeframe="5m",
    edge="Fixing flow near 10:00 ET is price-insensitive and skewed down; pressure fades after. Losers: fix sellers. "
    "Breaks on USD/rates news; the 2015 auction reform may have removed it.",
)
def gold_fix_rebound(bars: pd.DataFrame) -> pd.Series:
    skip = event_days(bars, "cpi", "nfp", "fomc", "halfday") | gap_shocks(bars)
    move = (bars["Close"] / session_open(bars) - 1).to_numpy()
    close, days, times, dates = bars["Close"].to_numpy(), day_codes(bars), bars.index.time, bars.index.date
    out = np.zeros(len(bars))
    held, entry = False, 0.0
    for i in range(len(bars)):
        if i and days[i] != days[i - 1]:
            held = False
        if held:
            gain = close[i] / entry - 1
            if times[i] >= EXIT or gain >= TARGET or gain <= -STOP:
                held = False
        elif times[i] == ENTRY and move[i] <= DROP and dates[i] not in skip:
            held, entry = True, close[i]
        out[i] = float(held)
    return pd.Series(out, index=bars.index)
