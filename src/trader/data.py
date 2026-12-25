"""Historical bar loading. Alpaca when keys are present, Yahoo otherwise. Supports RTH, extended, and 23/5."""

from __future__ import annotations

import datetime as dt
import os

import pandas as pd

from trader.bars import COLUMNS, MARKET_TZ, TIMEFRAMES, BarsError, validate_bars
from trader.sessions import in_session, validate_session
from trader.strategies._calendar import rth_close_time

SESSION_START = dt.time(9, 30)
SESSION_END = dt.time(16, 0)

# Yahoo caps intraday history: ~60 days for minute bars, ~730 days for hourly; daily goes back 10+ years.
YAHOO_MAX_DAYS = {"1m": 7, "5m": 59, "15m": 59, "30m": 59, "1h": 729, "1d": 3650}


def has_alpaca_keys() -> bool:
    return bool(os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY"))


def _filter_session(bars: pd.DataFrame, timeframe: str = "5m", session: str = "rth") -> pd.DataFrame:
    local = bars.tz_convert(MARKET_TZ)
    if timeframe == "1d":
        return local
    if session == "rth":
        times = local.index.time
        dates = local.index.date
        close_by_date = {d: rth_close_time(pd.Timestamp(d)) for d in set(dates)}
        mask = [SESSION_START <= t < close_by_date[d] for t, d in zip(times, dates)]
        return local[mask]
    mask = [in_session(ts, session) for ts in local.index]
    return local[mask]


def _from_yahoo(symbol: str, timeframe: str, days: int, session: str = "rth", feed: str = "auto") -> pd.DataFrame:
    import yfinance as yf

    limit = YAHOO_MAX_DAYS[timeframe]
    if days > limit:
        raise BarsError(f"Yahoo serves at most {limit} days of {timeframe} bars; asked for {days}")
    prepost = session in ("extended", "23x5") and timeframe != "1d"
    raw = yf.Ticker(symbol).history(period=f"{days}d", interval=timeframe, auto_adjust=True, prepost=prepost)
    if raw.empty:
        raise BarsError(f"Yahoo returned no data for {symbol} {timeframe}")
    return raw[list(COLUMNS)]


def _resolve_alpaca_feed(feed: str, session: str):
    from alpaca.data.enums import DataFeed

    chosen = feed.lower()
    if chosen == "auto":
        env_feed = os.getenv("ALPACA_DATA_FEED", "").strip().lower()
        if env_feed:
            chosen = env_feed
        else:
            chosen = "overnight" if session == "23x5" else "iex"
    mapping = {
        "iex": DataFeed.IEX,
        "sip": DataFeed.SIP,
        "delayed_sip": DataFeed.DELAYED_SIP,
        "boats": DataFeed.BOATS,
        "overnight": DataFeed.OVERNIGHT,
    }
    if chosen not in mapping:
        raise BarsError(f"unknown Alpaca data feed {feed!r}; expected one of {sorted(mapping)}")
    return mapping[chosen]


def _from_alpaca(symbol: str, timeframe: str, days: int, session: str = "rth", feed: str = "auto") -> pd.DataFrame:
    from alpaca.data.enums import Adjustment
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
        feed=_resolve_alpaca_feed(feed, session),
        adjustment=Adjustment.ALL,  # raw prices turn splits into fake -50% / +400% overnight moves
    )
    raw = client.get_stock_bars(request).df
    if raw.empty:
        raise BarsError(f"Alpaca returned no data for {symbol} {timeframe}")
    raw = raw.xs(symbol, level="symbol")
    return raw.rename(columns={c.lower(): c for c in COLUMNS})[list(COLUMNS)]


def load_bars(
    symbol: str,
    timeframe: str,
    days: int,
    source: str = "auto",
    session: str = "rth",
    feed: str = "auto",
) -> pd.DataFrame:
    if timeframe not in TIMEFRAMES:
        raise BarsError(f"unknown timeframe {timeframe!r}; expected one of {sorted(TIMEFRAMES)}")
    if days <= 0:
        raise BarsError(f"days must be positive, got {days}")
    validate_session(session)
    if source == "auto":
        source = "alpaca" if has_alpaca_keys() else "yahoo"
    loaders = {"alpaca": _from_alpaca, "yahoo": _from_yahoo}
    if source not in loaders:
        raise BarsError(f"unknown source {source!r}; expected one of {sorted(loaders)}")
    bars = validate_bars(_filter_session(loaders[source](symbol.upper(), timeframe, days, session, feed), timeframe, session).dropna())
    bars.attrs["symbol"] = symbol.upper()  # event-aware strategies filter by the symbol's own calendar
    bars.attrs["session"] = session
    return bars
