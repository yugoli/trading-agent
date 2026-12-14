"""Single-stock levered-ETF rebalancing: last-25-minute continuation (idea 2026-12-10-am-a).

Source: Barbon, Beckmeyer, Buraschi & Moerke, https://papers.ssrn.com/abstract=3925725
At the 15:30 ET close, |move vs prior close| >= 3% with price on the same side of session VWAP ->
hold that side to 15:55, 1% adverse stop on 5m closes. `letf_close_flow` is the long-only leg for
any stock; `letf_close_flow_pair` also takes the down side through an inverse ETF.
EVENT FILTER: skip FOMC, supply and half days; trade through other macro, earnings and gap days.
Quad witching is not in events.csv, so it is not filtered historically.
"""

import datetime as dt

import numpy as np
import pandas as pd

from trader.strategies._intraday import FLAT_FROM, day_codes, previous_close, session_vwap
from trader.strategies._morning_1210 import event_days
from trader.strategy import register

DECISION = dt.time(15, 25)  # this 5m bar closes at 15:30
MIN_MOVE = 0.03
STOP = 0.01
EDGE = (
    "Levered single-stock ETFs must trade with the day's move into the close whatever the price. Losers: their "
    "holders. Breaks when arbitrageurs pre-position the flow or dealers' long gamma offsets it."
)


def close_flow(bars: pd.DataFrame, min_move: float, use_vwap: bool, both_sides: bool) -> pd.Series:
    skip = event_days(bars, "fomc", "supply", "halfday")
    close = bars["Close"].to_numpy()
    vwap = session_vwap(bars).to_numpy()
    prev = previous_close(bars).to_numpy()
    days, times, dates = day_codes(bars), bars.index.time, bars.index.date
    out = np.zeros(len(bars))
    side, entry, done = 0, 0.0, False
    for i in range(len(bars)):
        if i and days[i] != days[i - 1]:
            side, done = 0, False
        if side and (times[i] >= FLAT_FROM or side * (close[i] / entry - 1) <= -STOP):
            side = 0
        elif not done and DECISION <= times[i] < dt.time(15, 35):
            done = True
            move = close[i] / prev[i] - 1
            if dates[i] not in skip and np.isfinite(move):
                if move >= min_move and (not use_vwap or close[i] > vwap[i]):
                    side = 1
                elif both_sides and move <= -min_move and (not use_vwap or close[i] < vwap[i]):
                    side = -1
                entry = close[i]
        out[i] = side
    return pd.Series(out, index=bars.index)


@register("letf_close_flow", source="https://papers.ssrn.com/abstract=3925725", timeframe="5m", edge=EDGE)
def letf_close_flow(bars: pd.DataFrame) -> pd.Series:
    return close_flow(bars, MIN_MOVE, True, False)


@register("letf_close_flow_pair", source="https://papers.ssrn.com/abstract=3925725", timeframe="5m", edge=EDGE, signed=True)
def letf_close_flow_pair(bars: pd.DataFrame) -> pd.Series:
    return close_flow(bars, MIN_MOVE, True, True)


@register(
    "bond_close_momentum",
    source="https://doi.org/10.1016/j.jfineco.2021.04.029",
    timeframe="5m",
    edge="Dealer hedging and levered products extend the bond day's move into the close. Losers: closing liquidity "
    "providers. Breaks on low-move days.",
    signed=True,
)
def bond_close_momentum(bars: pd.DataFrame) -> pd.Series:
    """Idea 2026-12-10-am-k: |TLT move vs prior close| > 0.4% at 15:30, hold TLT or TBF to 15:55."""
    return close_flow(bars, 0.004, False, True)
