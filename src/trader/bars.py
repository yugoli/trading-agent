"""Bar validation and resampling. Bars are OHLCV frames indexed by bar START time (tz-aware)."""

from __future__ import annotations

import pandas as pd

COLUMNS = ("Open", "High", "Low", "Close", "Volume")
MARKET_TZ = "America/New_York"

# timeframe -> pandas offset alias
TIMEFRAMES = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "1d": "1D"}

_AGG = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}


class BarsError(ValueError):
    pass


def timeframe_delta(timeframe: str) -> pd.Timedelta:
    if timeframe not in TIMEFRAMES:
        raise BarsError(f"unknown timeframe {timeframe!r}; expected one of {sorted(TIMEFRAMES)}")
    return pd.Timedelta(TIMEFRAMES[timeframe])


def validate_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Fail fast on malformed market data. Returns the frame unchanged."""
    missing = [c for c in COLUMNS if c not in bars.columns]
    if missing:
        raise BarsError(f"missing columns: {missing}")
    if bars.empty:
        raise BarsError("bars are empty")
    if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
        raise BarsError("index must be a timezone-aware DatetimeIndex")
    if not bars.index.is_monotonic_increasing or bars.index.has_duplicates:
        raise BarsError("index must be sorted ascending with no duplicates")
    if bars[list(COLUMNS)].isna().any().any():
        raise BarsError("bars contain NaN values")
    return bars


def completed_bars(one_min: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Aggregate 1-minute bars into `timeframe` bars, dropping a trailing partial bucket."""
    delta = timeframe_delta(timeframe)
    validate_bars(one_min)
    out = (
        one_min[list(COLUMNS)]
        .resample(TIMEFRAMES[timeframe], label="left", closed="left")
        .agg(_AGG)
        .dropna(subset=["Open"])
    )
    if timeframe == "1d":
        from trader.strategies._calendar import is_half_day

        # Trigger daily strategies 6 minutes before close (12:54 on half days, 15:54 on full days)
        # so orders fill during regular market hours instead of after the close.
        close_h, close_m = (12, 54) if is_half_day(out.index[-1]) else (15, 54)
        last_minute_needed = out.index[-1] + pd.Timedelta(hours=close_h, minutes=close_m)
    else:
        last_minute_needed = out.index[-1] + delta - pd.Timedelta("1min")
    if one_min.index[-1] < last_minute_needed:
        out = out.iloc[:-1]
    return out
