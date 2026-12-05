"""Late-day momentum on big up days, with an event filter. Flat overnight.

Rules from Baltussen, Da, Lammers & Martens (JFE 2021), "Hedging demand and market intraday
momentum": the return from the prior close into the last half hour predicts the last half hour,
because short-gamma dealers and leveraged-ETF rebalancers trade with the day's move into the close.
Out-of-sample test of the parent rule (Gao et al. 2018) on NQ, which failed unfiltered:
https://github.com/nqedgelab/nq-h002-intraday-momentum

  - at the close of the 15:25 bar, if price is more than +0.5% above the prior session close, go long
    (fill at the 15:30 open)
  - flat on the 15:50 bar (fill at the 15:55 open); no stop, no target
  - EVENT FILTER: skip FOMC days, days a top-10 holding reports after the close, mega-supply days
    (large IPOs), early-close days, and sessions that opened with a gap over 2x its 20-day median

Dropped from the original: the short side (down days), volatility scaling, futures.
"""

import datetime as dt

import numpy as np
import pandas as pd

from trader.events import Calendar, bars_symbol, gap_shock_days, load_calendar
from trader.strategies._intraday import FLAT_FROM, previous_close
from trader.strategy import register

DECISION_BAR = dt.time(15, 25)
MIN_DAY_RETURN = 0.005
SKIP_KINDS = frozenset({"fomc", "earnings_amc", "supply", "halfday"})


def blocked_days(bars: pd.DataFrame, calendar: Calendar) -> frozenset[dt.date]:
    return calendar.days(SKIP_KINDS, bars_symbol(bars)) | gap_shock_days(bars)


def late_day_targets(bars: pd.DataFrame, calendar: Calendar) -> pd.Series:
    day_return = bars["Close"] / previous_close(bars) - 1
    times = bars.index.time
    dates = bars.index.date
    blocked = blocked_days(bars, calendar)
    fires = (times == DECISION_BAR) & (day_return > MIN_DAY_RETURN).to_numpy() & np.array([d not in blocked for d in dates])
    signal = pd.Series(np.where(times == DECISION_BAR, fires.astype(float), np.nan), index=bars.index)
    held = signal.groupby(dates).ffill().fillna(0.0)
    in_window = np.array([DECISION_BAR <= t < FLAT_FROM for t in times])
    return (held * in_window).astype(float)


@register("late_day_gamma", source="Baltussen et al. JFE 2021; https://github.com/nqedgelab/nq-h002-intraday-momentum", timeframe="5m",
    edge="Flow: on big up days, short-gamma dealers and leveraged-ETF rebalancers must buy into the close regardless of price. Fails when dealers are long gamma, the move is too small to beat costs, or the flow is pre-positioned.",
)
def late_day_gamma(bars: pd.DataFrame) -> pd.Series:
    return late_day_targets(bars, load_calendar())
