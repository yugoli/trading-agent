"""Shared causal helpers for intraday strategies. Nothing here looks past the current bar."""

import datetime as dt

import numpy as np
import pandas as pd

from trader.strategies._calendar import intraday_flat_time

FLAT_FROM = dt.time(15, 50)  # bar start at which every intraday strategy signals flat on full days


def session_dates(bars: pd.DataFrame) -> pd.DatetimeIndex:
    return bars.index.normalize()


def session_vwap(bars: pd.DataFrame) -> pd.Series:
    """Volume-weighted average price, reset each session."""
    dates = session_dates(bars)
    typical = (bars["High"] + bars["Low"] + bars["Close"]) / 3
    cum_value = (typical * bars["Volume"]).groupby(dates).cumsum()
    cum_volume = bars["Volume"].groupby(dates).cumsum()
    return (cum_value / cum_volume).where(cum_volume > 0, typical)


def previous_close(bars: pd.DataFrame) -> pd.Series:
    """Prior session's final close, repeated on every bar of the current session."""
    dates = session_dates(bars)
    last_by_day = bars["Close"].groupby(dates).last().shift(1)
    return pd.Series(dates.map(last_by_day), index=bars.index, dtype=float)


def session_open(bars: pd.DataFrame) -> pd.Series:
    return bars["Open"].groupby(session_dates(bars)).transform("first")


def bar_number(bars: pd.DataFrame) -> np.ndarray:
    """0-based position of each bar within its session."""
    return bars.groupby(session_dates(bars)).cumcount().to_numpy()


def day_codes(bars: pd.DataFrame) -> np.ndarray:
    return session_dates(bars).asi8


def at_or_after(bars: pd.DataFrame, when: dt.time) -> np.ndarray:
    return np.array([t >= when for t in bars.index.time])


def at_or_after_flat(bars: pd.DataFrame, minutes_before_close: int = 10) -> np.ndarray:
    """Boolean mask for bars at/after each session's flat time (12:50 on half days, 15:50 full days)."""
    dates = bars.index.date
    times = bars.index.time
    flat_by_date = {d: intraday_flat_time(pd.Timestamp(d), minutes_before_close) for d in set(dates)}
    return np.array([t >= flat_by_date[d] for t, d in zip(times, dates)])
