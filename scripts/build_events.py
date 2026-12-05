"""Build data/events.csv: the dated event calendar that event-aware strategies read.

Every row is known before the day it describes (scheduled releases, announced
earnings dates, exchange holidays), so filtering on it adds no lookahead.

Sources:
  - FOMC decision days: federalreserve.gov/monetarypolicy/fomccalendars.htm (second day of each meeting)
  - CPI, PCE and jobs-report (NFP) release days: TradingView economic calendar, US, high importance
  - Earnings dates and times: Yahoo Finance (yfinance get_earnings_dates) for top-10 ETF holdings
  - NYSE holidays and early closes: NYSE published calendar
  - Mega-supply events (IPOs/secondaries >= $10B): entered by hand, see SUPPLY

Run from the repo root:  uv run python scripts/build_events.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd

OUT = Path("data/events.csv")

FOMC = [
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
]
CPI = [
    "2024-11-13", "2024-12-11", "2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10", "2025-05-13", "2025-06-11",
    "2025-07-15", "2025-08-12", "2025-09-11", "2025-10-24", "2026-01-13", "2026-02-13", "2026-03-11", "2026-04-10",
    "2026-05-12", "2026-06-10", "2026-07-14", "2026-08-12", "2026-09-11", "2026-10-14", "2026-11-10", "2026-12-10",
]
NFP = [
    "2024-11-01", "2024-12-06", "2025-01-10", "2025-02-07", "2025-03-07", "2025-04-04", "2025-05-02", "2025-06-06",
    "2025-07-03", "2025-08-01", "2025-09-05", "2025-11-20", "2025-12-16", "2026-01-09", "2026-02-11", "2026-03-06",
    "2026-04-03", "2026-05-08", "2026-06-05", "2026-07-02", "2026-08-07", "2026-09-04", "2026-10-02", "2026-11-06",
    "2026-12-04",
]
PCE = [
    "2024-11-27", "2024-12-20", "2025-01-31", "2025-02-28", "2025-03-28", "2025-04-30", "2025-05-30", "2025-06-27",
    "2025-07-31", "2025-08-29", "2025-09-26", "2025-12-05", "2026-01-22", "2026-02-20", "2026-03-13", "2026-04-09",
    "2026-04-30", "2026-05-28", "2026-06-25", "2026-07-30", "2026-08-26", "2026-09-30", "2026-10-29", "2026-11-25",
]
HOLIDAYS = [
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02",
    "2024-11-28", "2024-12-25", "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26",
    "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25", "2026-01-01", "2026-01-19", "2026-02-16",
    "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
]
HALF_DAYS = ["2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24"]

# Top-10 holdings by weight (approximate, late 2026). IWM has no single holding above ~1%, so it has none.
TOP_HOLDINGS = {
    "SPY": ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AVGO", "TSLA", "JPM", "LLY"],
    "QQQ": ["NVDA", "AAPL", "MSFT", "AMZN", "AVGO", "META", "GOOGL", "TSLA", "NFLX", "COST"],
    "DIA": ["GS", "CAT", "MSFT", "HD", "SHW", "V", "AXP", "AMGN", "MCD", "JPM"],
    "XLK": ["NVDA", "AAPL", "MSFT", "AVGO", "ORCL", "PLTR", "AMD", "CSCO", "IBM", "CRM"],
}
# (date, ETFs affected, label). Pricing day and first trading day both listed. Dates as reported in the press.
SUPPLY = [
    ("2026-11-18", "SPY|QQQ|XLK", "ANT IPO prices (~$60B)"),
    ("2026-11-19", "SPY|QQQ|XLK", "ANT IPO first trade"),
]


def _earnings_rows() -> list[dict[str, str]]:
    import yfinance as yf

    owners: dict[str, set[str]] = {}
    for etf, names in TOP_HOLDINGS.items():
        for name in names:
            owners.setdefault(name, set()).add(etf)
    rows = []
    for ticker, etfs in sorted(owners.items()):
        try:
            dates = yf.Ticker(ticker).get_earnings_dates(limit=16)
        except Exception as error:  # network or Yahoo schema change: fail the build, never write a partial file
            raise SystemExit(f"earnings dates for {ticker} failed: {error}") from error
        if dates is None or dates.empty:
            raise SystemExit(f"no earnings dates returned for {ticker}")
        for stamp in dates.index:
            local = pd.Timestamp(stamp).tz_convert("America/New_York")
            if local.year < 2024:
                continue
            kind = "earnings_bmo" if local.hour < 12 else "earnings_amc"
            rows.append({"date": local.date().isoformat(), "kind": kind, "affects": "|".join(sorted(etfs)), "label": f"{ticker} earnings"})
    return rows


def build() -> list[dict[str, str]]:
    rows = []
    for kind, days, label in [
        ("fomc", FOMC, "FOMC decision"), ("cpi", CPI, "CPI"), ("nfp", NFP, "jobs report"), ("pce", PCE, "PCE"),
        ("holiday", HOLIDAYS, "market closed"), ("halfday", HALF_DAYS, "early close"),
    ]:
        rows += [{"date": d, "kind": kind, "affects": "*", "label": label} for d in days]
    rows += [{"date": d, "kind": "supply", "affects": etfs, "label": label} for d, etfs, label in SUPPLY]
    rows += _earnings_rows()
    return sorted(rows, key=lambda r: (r["date"], r["kind"], r["label"]))


def main() -> int:
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "kind", "affects", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} events to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
