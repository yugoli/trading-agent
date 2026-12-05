"""IBS close-near-low reversion on index ETFs, with an event filter. Holds overnight.

Rules from https://github.com/samedame/ibs-callout-bot (also
https://github.com/toniker10/SPY-IBS-Mean-Reversion-Strategy), run on 5-minute bars:
  - daily IBS = (close - low) / (high - low), built from the session's bars
  - on the session's last bar, if IBS < 0.10, go long (fills at the next session's open)
  - exit on the last bar of a session that closes above the prior session's high,
    or after 10 sessions held (fills at the next open)
  - EVENT FILTER on new entries only: no entry if the next session has FOMC, CPI or a jobs report;
    if a top-10 holding reports tonight, tomorrow before the open, or tomorrow after the close;
    if a mega-supply event (large IPO) is today or tomorrow; or if today opened with a gap over 2x
    its 20-day median (news-driven selling does not revert). Open positions are held through events.

Dropped from the original: the 25% sleeve sizing (sizing comes from `trader compare`), daily bars.
Changed from the proposal: 5m bars instead of 1h, because clock-aligned hourly bars lose 09:30-10:00
and with it many daily highs and lows.
"""

import datetime as dt

import numpy as np
import pandas as pd

from trader.events import Calendar, bars_symbol, gap_shock_days, load_calendar
from trader.strategy import register

ENTRY_IBS_BELOW = 0.10
MAX_SESSIONS_HELD = 10
LAST_BAR = dt.time(15, 55)
LAST_BAR_HALF_DAY = dt.time(12, 55)
NEXT_SESSION_MACRO = frozenset({"fomc", "cpi", "nfp"})
EARNINGS_AMC = frozenset({"earnings_amc"})
EARNINGS_BMO = frozenset({"earnings_bmo"})
SUPPLY = frozenset({"supply"})


def _entry_blocked(day: dt.date, symbol: str | None, calendar: Calendar, shocked: frozenset[dt.date]) -> bool:
    nxt = calendar.next_session(day)
    return (
        nxt in calendar.days(NEXT_SESSION_MACRO, None)
        or day in calendar.days(EARNINGS_AMC, symbol)
        or nxt in calendar.days(EARNINGS_BMO | EARNINGS_AMC, symbol)
        or bool({day, nxt} & calendar.days(SUPPLY, symbol))
        or day in shocked
    )


def ibs_targets(bars: pd.DataFrame, calendar: Calendar) -> pd.Series:
    symbol = bars_symbol(bars)
    half_days = calendar.days(frozenset({"halfday"}), None)
    shocked = gap_shock_days(bars)
    dates = bars.index.date
    times = bars.index.time
    high = bars["High"].groupby(dates).cummax().to_numpy()
    low = bars["Low"].groupby(dates).cummin().to_numpy()
    close = bars["Close"].to_numpy()

    targets = np.zeros(len(bars))
    in_position = False
    sessions_held = 0
    prior_high = np.nan
    for i in range(len(bars)):
        day = dates[i]
        if i > 0 and dates[i - 1] != day and in_position:
            sessions_held += 1
        is_last = times[i] == (LAST_BAR_HALF_DAY if day in half_days else LAST_BAR)
        if is_last:
            if in_position:
                if close[i] > prior_high or sessions_held >= MAX_SESSIONS_HELD:
                    in_position = False
            else:
                span = high[i] - low[i]
                ibs = (close[i] - low[i]) / span if span > 0 else 0.5
                if ibs < ENTRY_IBS_BELOW and not _entry_blocked(day, symbol, calendar, shocked):
                    in_position = True
                    sessions_held = 0
            prior_high = high[i]
        targets[i] = 1.0 if in_position else 0.0
    return pd.Series(targets, index=bars.index)


@register("ibs_reversion", source="https://github.com/samedame/ibs-callout-bot", timeframe="5m",
    edge="Liquidity provision: an index ETF closing in the bottom 10% of its range reflects forced, price-insensitive selling (stops, close imbalances, de-risking) that reverts in 1-3 days. Fails in crashes that keep making lower lows.",
)
def ibs_reversion(bars: pd.DataFrame) -> pd.Series:
    return ibs_targets(bars, load_calendar())
