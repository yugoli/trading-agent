"""Fetch and cache 1-minute SIP RTH bars from Alpaca for QQQ, SPY, DIA, IWM (2016-2026)."""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from dotenv import load_dotenv

CACHE_DIR = Path("data/cache/etf_1m")
DEFAULT_SYMBOLS = ("QQQ", "SPY", "DIA", "IWM")


def _load_keys() -> tuple[str, str]:
    for candidate in (Path(".env"), Path.home() / "data/trading-agent/.env"):
        if candidate.exists():
            load_dotenv(candidate, override=False)
    key = os.getenv("ALPACA_API_KEY", "")
    secret = os.getenv("ALPACA_SECRET_KEY", "")
    if not key or not secret:
        raise RuntimeError("ALPACA_API_KEY / ALPACA_SECRET_KEY not available")
    return key, secret


def fetch_symbol(
    client: StockHistoricalDataClient,
    symbol: str,
    start_year: int = 2016,
    end_date: dt.date = dt.date(2026, 12, 24),
    cache_dir: Path = CACHE_DIR,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{symbol}_1m_sip.npz"
    if out_path.exists():
        print(f"[{symbol}] cached at {out_path}", flush=True)
        return out_path

    # Fetch in 6-month chunks to stay fast and resilient
    chunks: list[pd.DataFrame] = []
    cur = dt.date(start_year, 1, 1)
    while cur <= end_date:
        # Step ~6 months
        nxt_year = cur.year + (1 if cur.month > 6 else 0)
        nxt_month = 1 if cur.month > 6 else 7
        chunk_end = min(dt.date(nxt_year, nxt_month, 1) - dt.timedelta(days=1), end_date)
        start_ts = dt.datetime(cur.year, cur.month, cur.day, 0, 0, tzinfo=dt.timezone.utc)
        end_ts = dt.datetime(chunk_end.year, chunk_end.month, chunk_end.day, 23, 59, tzinfo=dt.timezone.utc)

        t0 = time.monotonic()
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame(1, TimeFrameUnit.Minute),
            start=start_ts,
            end=end_ts,
            feed=DataFeed.SIP,
            adjustment=Adjustment.ALL,
        )
        df = client.get_stock_bars(req).df
        elapsed = time.monotonic() - t0
        if not df.empty:
            df = df.xs(symbol, level="symbol")
            # Keep 09:30..16:00 ET (inclusive of 16:00 bar for close inspection; exclude after-hours noise)
            et = df.index.tz_convert("America/New_York")
            mins = et.hour * 60 + et.minute
            mask = (mins >= 9 * 60 + 30) & (mins <= 16 * 60)
            df = df.loc[mask, ["open", "high", "low", "close", "volume", "vwap"]]
            chunks.append(df)
            print(f"[{symbol}] {cur}..{chunk_end}: {len(df):,} RTH bars ({elapsed:.1f}s)", flush=True)
        else:
            print(f"[{symbol}] {cur}..{chunk_end}: 0 bars ({elapsed:.1f}s)", flush=True)
        cur = chunk_end + dt.timedelta(days=1)

    full = pd.concat(chunks).sort_index()
    full = full[~full.index.duplicated(keep="last")]
    ts_ns = full.index.tz_convert("UTC").asi8
    np.savez_compressed(
        out_path,
        ts_ns=ts_ns,
        open=full["open"].to_numpy(dtype=np.float64),
        high=full["high"].to_numpy(dtype=np.float64),
        low=full["low"].to_numpy(dtype=np.float64),
        close=full["close"].to_numpy(dtype=np.float64),
        volume=full["volume"].to_numpy(dtype=np.float64),
        vwap=full["vwap"].to_numpy(dtype=np.float64),
    )
    print(f"[{symbol}] saved {len(full):,} bars -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--start-year", type=int, default=2016)
    parser.add_argument("--end-date", default="2026-12-24")
    args = parser.parse_args()

    key, secret = _load_keys()
    client = StockHistoricalDataClient(key, secret)
    end_date = dt.date.fromisoformat(args.end_date)
    for sym in [s.strip().upper() for s in args.symbols.split(",") if s.strip()]:
        fetch_symbol(client, sym, start_year=args.start_year, end_date=end_date)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
