"""Country-ETF overreaction to the US session, reversed overnight (idea 2026-12-10-am-b).

Source: Levy & Lieberman (JBF 2013), https://ideas.repec.org/a/eee/jbfina/v37y2013i5p1412-1421.html
Down >= 0.75% from the US open by the 15:45 bar -> buy, sell after the next session's first bar.
Simplifications: the ETF's own US-session return stands in for the US-driven part (no SPY leg), and the
exit is the next US open, not the home-market reopen: the overnight feed carries no RTH bars to join.
EVENT FILTER: no entry on FOMC/supply/half days, the eve of CPI/NFP/PCE, or gap-shock days.
PPI and retail sales are not in events.csv, so their eves are not filtered historically.
"""

import datetime as dt

import numpy as np
import pandas as pd

from trader.strategies._intraday import day_codes, session_open
from trader.strategies._morning_1210 import eve_of, event_days, gap_shocks
from trader.strategy import register

DROP = -0.0075
ENTRY = dt.time(15, 45)


@register(
    "country_etf_reversal",
    source="https://ideas.repec.org/a/eee/jbfina/v37y2013i5p1412-1421.html",
    timeframe="5m",
    edge="With Asia and Europe shut, country ETFs overreact to US returns and correct when home markets reopen. "
    "Losers: US traders using them as an S&P proxy. Breaks when the US move is real global news.",
)
def country_etf_reversal(bars: pd.DataFrame) -> pd.Series:
    skip = event_days(bars, "fomc", "supply", "halfday") | eve_of(event_days(bars, "cpi", "nfp", "pce")) | gap_shocks(bars)
    move = (bars["Close"] / session_open(bars) - 1).to_numpy()
    days, times, dates = day_codes(bars), bars.index.time, bars.index.date
    out = np.zeros(len(bars))
    held = False
    for i in range(len(bars)):
        if i and days[i] != days[i - 1]:
            held = False
        if times[i] == ENTRY and move[i] <= DROP and dates[i] not in skip:
            held = True
        out[i] = float(held)
    return pd.Series(out, index=bars.index)
