"""Opening Range Breakout on a leveraged ETF pair, both directions (TQQQ long / SQQQ short side).

Rules from a friend's live paper "day agent" playbook:
  orb(or_min=15, stop_pct=1.5, target_pct=3.0, max_trades=1, both_sides=True,
      reentry_after_stop=True, reentry_before=11:30, reentry_target_pct=2.0, reentry_fresh=True)

  - opening range = first 15 minutes of the long ETF (TQQQ)
  - close above the range -> hold the long ETF (+1); close below -> hold the inverse ETF (-1)
  - stop 1.5% against the position, target 3% in favour; one trade per day
  - if that trade is stopped out before 11:30, one re-entry is allowed with a 2% target, but only
    on a fresh breakout: price must first close back inside the range
  - flat from the 15:45 bar, so the position is gone by 15:50

Assumptions where the playbook is silent (flag these to the friend):
  - stop/target percentages are measured on the ETF held, not on QQQ
  - the inverse ETF's move is taken as the mirror of the long ETF's (true intraday to within a few bps)
  - first entries also stop at 11:30, same as the original ORB repo
  - stops and targets fire on bar closes; the friend uses real bracket orders that fill intrabar
"""

import datetime as dt

import pandas as pd

from trader.strategies._calendar import intraday_flat_time
from trader.strategy import register

OR_MINUTES = 15
STOP_PCT = 1.5
TARGET_PCT = 3.0
REENTRY_TARGET_PCT = 2.0
ENTRY_CUTOFF = dt.time(11, 30)
REENTRY_BEFORE = dt.time(11, 30)
FLAT_FROM = dt.time(15, 45)
BOTH_SIDES = True
REENTRY_AFTER_STOP = True
REENTRY_FRESH = True


def _one_day(day: pd.DataFrame) -> list[float]:
    range_end = day.index[0].normalize() + pd.Timedelta(hours=9, minutes=30 + OR_MINUTES)
    opening = day[day.index < range_end]
    if opening.empty:
        return [0.0] * len(day)
    high, low = float(opening["High"].max()), float(opening["Low"].min())
    targets = [0.0] * len(opening)

    side, entry, take_profit = 0, 0.0, 0.0
    flat_from = intraday_flat_time(day.index[0], 15)
    trades, last_exit_was_stop, armed = 0, False, True
    for ts, close in day.loc[day.index >= range_end, "Close"].items():
        now = ts.time()
        if side:
            move = side * (close / entry - 1) * 100  # % gain on the ETF held
            if move <= -STOP_PCT:
                side, last_exit_was_stop, armed = 0, True, not REENTRY_FRESH
            elif move >= take_profit or now >= flat_from:
                side, last_exit_was_stop = 0, False
        elif now < flat_from:
            if low <= close <= high:
                armed = True
            first = trades == 0 and now < ENTRY_CUTOFF
            again = REENTRY_AFTER_STOP and trades == 1 and last_exit_was_stop and armed and now < REENTRY_BEFORE
            if first or again:
                wanted = 1 if close > high else (-1 if BOTH_SIDES and close < low else 0)
                if wanted:
                    side, entry = wanted, close
                    take_profit = TARGET_PCT if trades == 0 else REENTRY_TARGET_PCT
                    trades += 1
        targets.append(float(side))
    return targets


@register(
    "orb_pair",
    source="friend's TQQQ/SQQQ day agent playbook (paper since 2026-11-13)",
    timeframe="5m",
    edge="Behavioral: the first 15 minutes absorb overnight news; a break of that range marks directional flow that "
    "persists, and 3x leverage turns a 0.5-1% QQQ trend day into a 1.5-3% move. Loses on chop days, where both "
    "breakouts fail and the re-entry doubles the stop.",
    signed=True,
)
def orb_pair(bars: pd.DataFrame) -> pd.Series:
    values: list[float] = []
    for _, day in bars.groupby(bars.index.date, sort=True):
        values.extend(_one_day(day))
    return pd.Series(values, index=bars.index)
