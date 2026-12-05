"""Historical bar loading. Alpaca when keys are present, Yahoo otherwise. Regular session only."""

from __future__ import annotations

import datetime as dt
import os

import pandas as pd

from trader.bars import COLUMNS, MARKET_TZ, TIMEFRAMES, BarsError, validate_bars

SESSION_START = dt.time(9, 30)
SESSION_END = dt.time(16, 0)

# Yahoo caps intraday history: ~60 days for minute bars, ~730 days for hourly; daily goes back 10+ years.
YAHOO_MAX_DAYS = {"1m": 7, "5m": 59, "15m": 59, "30m": 59, "1h": 729, "1d": 3650}


def has_alpaca_keys() -> bool:
    return bool(os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY"))


def _regular_session(bars: pd.DataFrame, timeframe: str = "5m") -> pd.DataFrame:
    local = bars.tz_convert(MARKET_TZ)
    if timeframe == "1d":
        return local
    times = local.index.time
    return local[(times >= SESSION_START) & (times < SESSION_END)]


def _from_yahoo(symbol: str, timeframe: str, days: int) -> pd.DataFrame:
    import yfinance as yf

    limit = YAHOO_MAX_DAYS[timeframe]
    if days > limit:
        raise BarsError(f"Yahoo serves at most {limit} days of {timeframe} bars; asked for {days}")
    raw = yf.Ticker(symbol).history(period=f"{days}d", interval=timeframe, auto_adjust=True)
    if raw.empty:
        raise BarsError(f"Yahoo returned no data for {symbol} {timeframe}")
    return raw[list(COLUMNS)]


def _from_alpaca(symbol: str, timeframe: str, days: int) -> pd.DataFrame:
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    if timeframe == "1d":
        frame = TimeFrame(1, TimeFrameUnit.Day)
    else:
        amount = int(pd.Timedelta(TIMEFRAMES[timeframe]).total_seconds() // 60)
        frame = TimeFrame(1, TimeFrameUnit.Hour) if amount == 60 else TimeFrame(amount, TimeFrameUnit.Minute)
    from trader.net import harden

    client = harden(StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"]))
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=frame,
        start=dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days),
        feed=DataFeed.IEX,
        adjustment=Adjustment.ALL,  # raw prices turn splits into fake -50% / +400% overnight moves
    )
    raw = client.get_stock_bars(request).df
    if raw.empty:
        raise BarsError(f"Alpaca returned no data for {symbol} {timeframe}")
    raw = raw.xs(symbol, level="symbol")
    return raw.rename(columns={c.lower(): c for c in COLUMNS})[list(COLUMNS)]


def load_bars(symbol: str, timeframe: str, days: int, source: str = "auto") -> pd.DataFrame:
    if timeframe not in TIMEFRAMES:
        raise BarsError(f"unknown timeframe {timeframe!r}; expected one of {sorted(TIMEFRAMES)}")
    if days <= 0:
        raise BarsError(f"days must be positive, got {days}")
    if source == "auto":
        source = "alpaca" if has_alpaca_keys() else "yahoo"
    loaders = {"alpaca": _from_alpaca, "yahoo": _from_yahoo}
    if source not in loaders:
        raise BarsError(f"unknown source {source!r}; expected one of {sorted(loaders)}")
    bars = validate_bars(_regular_session(loaders[source](symbol.upper(), timeframe, days), timeframe).dropna())
    bars.attrs["symbol"] = symbol.upper()  # event-aware strategies filter by the symbol's own calendar
    return bars
