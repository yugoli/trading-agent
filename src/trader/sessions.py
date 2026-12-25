"""US equity market sessions including the 23/5 schedule (effective Dec 6, 2026).

Weekly schedule in America/New_York (ET):
  - Overnight:    21:00 - 04:00 ET (Sunday night through Thursday night)
  - Pre-Market:   04:00 - 09:30 ET (Mon-Fri trading days)
  - RTH:          09:30 - 16:00 ET (Mon-Fri trading days; official open/close crosses)
  - After-Hours:  16:00 - 20:00 ET (Mon-Fri trading days)
  - Maintenance:  20:00 - 21:00 ET daily (1-hour clearing / corporate-action pause)
  - Weekend:      Friday 20:00 ET -> Sunday 21:00 ET
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable

import pandas as pd

from trader.bars import MARKET_TZ
from trader.strategies._calendar import is_trading_day, next_trading_day, rth_close_time

SESSIONS = frozenset({"rth", "extended", "23x5"})

PREMARKET_START = dt.time(4, 0)
RTH_START = dt.time(9, 30)
RTH_END = dt.time(16, 0)
AFTERHOURS_END = dt.time(20, 0)
OVERNIGHT_START = dt.time(21, 0)


def validate_session(session: str) -> str:
    if session not in SESSIONS:
        raise ValueError(f"unknown session {session!r}; expected one of {sorted(SESSIONS)}")
    return session


def _to_et(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.tz_convert(MARKET_TZ) if ts.tzinfo is not None else ts.tz_localize(MARKET_TZ)


def session_phase(ts: pd.Timestamp) -> str:
    """Classify any timestamp into its US equity 23/5 market phase (ET)."""
    local = _to_et(ts)
    day = local.normalize()
    t = local.time()
    wd = day.weekday()  # Mon=0 .. Sun=6

    # Overnight window 21:00-23:59 belongs to the NEXT calendar day if that next day is a trading day.
    if t >= OVERNIGHT_START:
        tomorrow = day + pd.Timedelta(days=1)
        if is_trading_day(tomorrow):
            return "OVERNIGHT"
        return "WEEKEND_OR_HOLIDAY"

    # Daily maintenance window 20:00-21:00 ET (Mon-Thu nights before a trading day, or Fri close -> weekend)
    if AFTERHOURS_END <= t < OVERNIGHT_START:
        if is_trading_day(day):
            tomorrow = day + pd.Timedelta(days=1)
            return "MAINTENANCE" if is_trading_day(tomorrow) else "WEEKEND_OR_HOLIDAY"
        return "WEEKEND_OR_HOLIDAY"

    # 00:00-20:00 ET requires today to be an NYSE trading day
    if not is_trading_day(day):
        return "WEEKEND_OR_HOLIDAY"
    if t < PREMARKET_START:
        return "OVERNIGHT"
    if t < RTH_START:
        return "PREMARKET"
    if t < rth_close_time(day):
        return "RTH"
    return "AFTERHOURS"


def is_rth(ts: pd.Timestamp) -> bool:
    return session_phase(ts) == "RTH"


def in_session(ts: pd.Timestamp, session: str = "rth") -> bool:
    """Whether `ts` falls inside the allowed bar/trading window for `session`."""
    validate_session(session)
    phase = session_phase(ts)
    if session == "rth":
        return phase == "RTH"
    if session == "extended":
        return phase in ("PREMARKET", "RTH", "AFTERHOURS")
    return phase in ("OVERNIGHT", "PREMARKET", "RTH", "AFTERHOURS")


def _day_at(day: pd.Timestamp, clock: dt.time, offset_min: int = 0) -> pd.Timestamp:
    return day + pd.Timedelta(hours=clock.hour, minutes=clock.minute + offset_min)


def seconds_until_active(now: pd.Timestamp, sessions: Iterable[str], buffer_min: int = 5) -> float:
    """Return 0.0 if any deployed session is currently active (including `buffer_min` pre-open),
    otherwise seconds until the earliest deployed session opens next."""
    active_sessions = {validate_session(s) for s in sessions}
    if not active_sessions:
        active_sessions = {"rth"}

    local = _to_et(now)
    waits: list[float] = []
    for s in active_sessions:
        waits.append(_wait_for_one(local, s, buffer_min))
    return min(waits)


def _wait_for_one(local: pd.Timestamp, session: str, buffer_min: int) -> float:
    day = local.normalize()
    if session == "rth":
        open_at = _day_at(day, RTH_START, -buffer_min)
        close_at = _day_at(day, rth_close_time(day), buffer_min)
        if is_trading_day(day) and open_at <= local < close_at:
            return 0.0
        if is_trading_day(day) and local < open_at:
            return max(0.0, (open_at - local).total_seconds())
        nxt = next_trading_day(day).tz_localize(MARKET_TZ)
        return max(0.0, (_day_at(nxt, RTH_START, -buffer_min) - local).total_seconds())

    if session == "extended":
        open_at = _day_at(day, PREMARKET_START, -buffer_min)
        close_at = _day_at(day, AFTERHOURS_END, buffer_min)
        if is_trading_day(day) and open_at <= local < close_at:
            return 0.0
        if is_trading_day(day) and local < open_at:
            return max(0.0, (open_at - local).total_seconds())
        nxt = next_trading_day(day).tz_localize(MARKET_TZ)
        return max(0.0, (_day_at(nxt, PREMARKET_START, -buffer_min) - local).total_seconds())

    # 23x5: active continuously except daily 20:05-20:55 ET maintenance and Fri 20:05 -> Sun 20:55 ET
    if in_session(local, "23x5"):
        return 0.0
    # Check buffer right before 21:00 ET overnight open or right after 20:00 ET close
    tomorrow = day + pd.Timedelta(days=1)
    if is_trading_day(tomorrow):
        night_open = _day_at(day, OVERNIGHT_START, -buffer_min)
        if local >= night_open:
            return 0.0
        if local >= _day_at(day, AFTERHOURS_END, buffer_min) or not is_trading_day(day):
            return max(0.0, (night_open - local).total_seconds())
    # Otherwise find the next trading day; its overnight session opens the evening before at 21:00 ET
    nxt = next_trading_day(day).tz_localize(MARKET_TZ)
    eve = nxt - pd.Timedelta(days=1)
    target = _day_at(eve, OVERNIGHT_START, -buffer_min)
    return max(0.0, (target - local).total_seconds())


def seconds_until_pause(now: pd.Timestamp, sessions: Iterable[str], buffer_min: int = 5) -> float:
    """Seconds until the next clean stream disconnect pause for the union of `sessions`."""
    active_sessions = {validate_session(s) for s in sessions}
    if not active_sessions:
        active_sessions = {"rth"}

    local = _to_et(now)
    day = local.normalize()

    if "23x5" in active_sessions:
        # Pause cleanly at 20:00 + buffer ET on trading days for the 8-9 PM maintenance window
        if local.time() >= OVERNIGHT_START:
            # We are in tonight's overnight block; next maintenance pause is tomorrow at 20:05 ET
            tomorrow = day + pd.Timedelta(days=1)
            cutoff = _day_at(tomorrow, AFTERHOURS_END, buffer_min)
        else:
            cutoff = _day_at(day, AFTERHOURS_END, buffer_min)
        return max(0.0, (cutoff - local).total_seconds())

    end_clock = AFTERHOURS_END if "extended" in active_sessions else rth_close_time(day)
    cutoff = _day_at(day, end_clock, buffer_min)
    return max(0.0, (cutoff - local).total_seconds())
