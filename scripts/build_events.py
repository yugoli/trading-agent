"""Build data/events.csv: the dated event calendar that event-aware strategies read.

Every row is known before the day it describes (scheduled releases, announced
earnings dates, exchange holidays), so filtering on it adds no lookahead.

Sources:
  - FOMC decision days: federalreserve.gov/monetarypolicy/fomccalendars.htm (second day of each meeting)
  - CPI, PCE and jobs-report (NFP) release days: TradingView economic calendar, US, high importance
  - Earnings dates and times: Yahoo Finance (yfinance get_earnings_dates) for top-10 ETF holdings
  - NYSE holidays and early closes: NYSE published calendar
  - Mega-supply events (IPOs/secondaries >= $10B): entered by hand, see SUPPLY
  - Lockups & major M&A/deal-break milestones: LOCKUPS, MA_EVENTS
  - Optional event-driven history flags (all $0 free feeds):
      --edgar     SEC EDGAR 8-K (Item 1.02 terminations / M&A) & SC 13D activist filings
      --form4     SEC EDGAR Form 4 open-market insider cluster buys
      --news      Alpaca NewsClient historical catalyst headlines (M&A, deal breaks, buybacks, FDA, CEO)
      --analysts  Yahoo Finance upgrades/downgrades for watchlist tickers
      --all-feeds enable --edgar, --form4, --news, and --analysts

Run from the repo root:  uv run python scripts/build_events.py [--all-feeds]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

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
# Extra single-stock watchlists for earnings and dividend-month strategies.
SINGLE_STOCK_EARNINGS = ["AVGO", "ORCL", "COST", "ADBE", "MU", "LULU", "MO", "VZ", "T", "ABBV", "PEP", "PFE"]
DIVIDEND_STOCKS = ["MO", "VZ", "T", "ABBV", "PEP", "PFE"]
# Treasury tenor -> bond ETFs affected (Lou, Yan & Zhang 2013)
AUCTION_TENOR_ETFS = {
    "3-Year": "IEI|GOVT",
    "10-Year": "IEF|GOVT",
    "30-Year": "TLT|GOVT",
}

# (date, ETFs affected, label). Pricing day and first trading day both listed. Dates as reported in the press.
SUPPLY = [
    ("2026-11-18", "SPY|QQQ|XLK", "ANT IPO prices (~$60B)"),
    ("2026-11-19", "SPY|QQQ|XLK", "ANT IPO first trade"),
]
# Known major IPO lockup cliffs (date, affected symbols, label)
LOCKUPS = [
    ("2026-12-08", "SPCX|SPY|QQQ", "SpaceX 180-day lockup expiry (~342M-798M shares)"),
]
# Known high-profile M&A announcements / deal breaks (date, affected symbols, label)
MA_EVENTS = [
    ("2026-12-07", "TSLA|SPCX", "Tesla-SpaceX merger talks break"),
]
# Broad liquid single-stock watchlist for optional EDGAR / Alpaca News / analyst-revision backfills
CATALYST_WATCHLIST = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "AMD", "COST",
    "ORCL", "NFLX", "JPM", "XOM", "UNH", "PLTR", "COIN", "MSTR", "CRWD", "SNOW",
    "SHOP", "UBER", "HOOD", "RIVN", "ARM", "LULU", "ADBE", "MU",
]
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "trading-agent (contact@example.com)")
_MA_RE = re.compile(
    r"\b(merger|acquire[a-z]*|acquisition|takeover|buyout|deal talks?|talks? fail[a-z]*|talks? collaps[a-z]*|terminat[a-z]*|walk[a-z]* away|abandon[a-z]*)\b",
    re.IGNORECASE,
)
_SHOCK_RE = re.compile(
    r"\b(activist|13d|spin-?off|buyback|repurchase|ceo (resign[a-z]*|step[a-z]*|exit[a-z]*|fired|ousted)|doj|ftc|antitrust|fda (approv[a-z]*|reject[a-z]*|crl)|lock-?up|guidance cut|raises? guidance|sec probe|subpoena)\b",
    re.IGNORECASE,
)


def _earnings_rows() -> list[dict[str, str]]:
    import yfinance as yf

    owners: dict[str, set[str]] = {}
    for etf, names in TOP_HOLDINGS.items():
        for name in names:
            owners.setdefault(name, set()).add(etf)
            owners[name].add(name)  # also tag the stock itself for single-stock earnings strategies
    for name in SINGLE_STOCK_EARNINGS:
        owners.setdefault(name, set()).add(name)

    rows = []
    for ticker, affects_set in sorted(owners.items()):
        try:
            dates = yf.Ticker(ticker).get_earnings_dates(limit=24)
        except Exception as error:  # network or Yahoo schema change: fail the build, never write a partial file
            raise SystemExit(f"earnings dates for {ticker} failed: {error}") from error
        if dates is None or dates.empty:
            continue
        for stamp in dates.index:
            local = pd.Timestamp(stamp).tz_convert("America/New_York")
            if local.year < 2022:
                continue
            kind = "earnings_bmo" if local.hour < 12 else "earnings_amc"
            rows.append({
                "date": local.date().isoformat(),
                "kind": kind,
                "affects": "|".join(sorted(affects_set)),
                "label": f"{ticker} earnings",
            })
    return rows


def _dividend_rows() -> list[dict[str, str]]:
    import yfinance as yf

    rows = []
    for ticker in DIVIDEND_STOCKS:
        try:
            divs = yf.Ticker(ticker).dividends
        except Exception as error:
            raise SystemExit(f"dividends for {ticker} failed: {error}") from error
        if divs is None or divs.empty:
            continue
        for stamp in divs.index:
            local = pd.Timestamp(stamp)
            if local.year < 2016:
                continue
            rows.append({
                "date": local.date().isoformat(),
                "kind": "ex_dividend",
                "affects": ticker,
                "label": f"{ticker} ex-dividend",
            })
    return rows


def _treasury_auction_rows() -> list[dict[str, str]]:
    """Fetch 3y, 10y, and 30y US Treasury note/bond auction dates (new issues + reopenings) since 2016."""
    import requests

    url = (
        "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
        "?filter=auction_date:gte:2016-01-01,security_type:in:(Note,Bond)"
        "&fields=auction_date,security_term,original_security_term,security_type"
        "&page[size]=5000"
    )
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    rows = []
    seen: set[tuple[str, str]] = set()
    for item in resp.json().get("data", []):
        orig = item.get("original_security_term")
        term = orig if orig and orig != "null" else item.get("security_term", "")
        affects = AUCTION_TENOR_ETFS.get(term)
        day = item.get("auction_date", "")
        if not affects or not day or day == "null":
            continue
        key = (day, term)
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "date": day,
            "kind": "treasury_auction",
            "affects": affects,
            "label": f"{term} Treasury auction",
        })
    return rows


TARGET_8K_ITEMS = frozenset({"1.01", "1.02", "2.01", "5.02"})


def _fetch_ticker_to_cik(headers: dict[str, str]) -> dict[str, str]:
    """Fetch SEC official ticker -> 10-digit zero-padded CIK mapping."""
    import requests

    resp = requests.get("https://www.sec.gov/files/company_tickers.json", headers=headers, timeout=20)
    resp.raise_for_status()
    mapping: dict[str, str] = {}
    for entry in resp.json().values():
        t = str(entry.get("ticker", "")).upper().strip()
        cik = entry.get("cik_str")
        if t and cik is not None:
            mapping[t] = f"{int(cik):010d}"
    return mapping


def _extract_8k_events_from_submissions(
    ticker: str,
    payload: dict,
    start: str,
    end: str,
) -> list[dict[str, str]]:
    """Extract material 8-K items (1.01/1.02/2.01/5.02) strictly from the company's own submissions JSON."""
    recent = payload.get("filings", {}).get("recent", {})
    forms = recent.get("form") or []
    dates = recent.get("filingDate") or []
    items_list = recent.get("items") or []
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for form, day_raw, items in zip(forms, dates, items_list):
        if form != "8-K":
            continue
        day = str(day_raw or "")[:10]
        if not day or day < start or day > end:
            continue
        matched = sorted({str(it).strip() for it in (items or []) if str(it).strip() in TARGET_8K_ITEMS})
        if not matched:
            continue
        key = (day, ticker)
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "date": day,
            "kind": "sec_8k",
            "affects": ticker,
            "label": f"{ticker} 8-K (Item {','.join(matched)})",
        })
    return rows


def _source_matches_cik(src: dict, cik10: str) -> bool:
    """Return True iff `cik10` matches one of the filing's actual subject/filer CIKs."""
    target = str(cik10).lstrip("0")
    if not target:
        return False
    ciks = {str(c).lstrip("0") for c in (src.get("ciks") or []) if c is not None}
    return target in ciks


def _edgar_rows(tickers: list[str] = CATALYST_WATCHLIST, start: str = "2023-01-01") -> list[dict[str, str]]:
    """Fetch company-matched SEC EDGAR 8-K (submissions API) and SC 13D (CIK-filtered EFTS) filings."""
    import requests

    headers = {"User-Agent": os.getenv("SEC_USER_AGENT", SEC_USER_AGENT), "Accept": "application/json"}
    end = dt.date.today().isoformat()
    try:
        ticker_to_cik = _fetch_ticker_to_cik(headers)
    except Exception as error:
        print(f"warn: EDGAR ticker-to-CIK lookup failed; skipping EDGAR events: {error}", file=sys.stderr)
        return []

    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for ticker in tickers:
        sym = ticker.upper().strip()
        cik10 = ticker_to_cik.get(sym)
        if not cik10:
            print(f"warn: EDGAR CIK not found for {sym}; skipping", file=sys.stderr)
            continue

        # 1) 8-K filings directly from the company's own official submissions JSON (zero mention noise)
        try:
            sub_resp = requests.get(
                f"https://data.sec.gov/submissions/CIK{cik10}.json",
                headers=headers,
                timeout=20,
            )
            sub_resp.raise_for_status()
            for row in _extract_8k_events_from_submissions(sym, sub_resp.json(), start, end):
                key = (row["date"], row["kind"], row["affects"])
                if key not in seen:
                    seen.add(key)
                    rows.append(row)
        except Exception as error:
            print(f"warn: EDGAR 8-K submissions for {sym} skipped: {error}", file=sys.stderr)

        # 2) SC 13D activist filings strictly filtered to subject/filer CIK
        params = {
            "forms": "SC 13D",
            "ciks": cik10,
            "dateRange": "custom",
            "startdt": start,
            "enddt": end,
            "from": "0",
            "size": "25",
        }
        try:
            resp = requests.get(
                "https://efts.sec.gov/LATEST/search-index",
                params=params,
                headers=headers,
                timeout=15,
            )
            resp.raise_for_status()
            hits = resp.json().get("hits", {}).get("hits", [])
        except Exception as error:
            print(f"warn: EDGAR SC 13D for {sym} skipped: {error}", file=sys.stderr)
            continue
        for hit in hits:
            src = hit.get("_source", {})
            if not _source_matches_cik(src, cik10):
                continue
            day = (src.get("file_date") or "")[:10]
            if not day:
                continue
            desc = (src.get("display_names") or [sym])[0]
            key = (day, "activist_13d", sym)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "date": day,
                "kind": "activist_13d",
                "affects": sym,
                "label": f"{sym} SC 13D: {str(desc)[:80]}",
            })
    return rows


def _alpaca_news_rows(tickers: list[str] = CATALYST_WATCHLIST, days: int = 365) -> list[dict[str, str]]:
    """Fetch historical breaking corporate-event headlines from Alpaca NewsClient (free with paper keys)."""
    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")
    if not (api_key and secret_key):
        print("warn: skipping --news (ALPACA_API_KEY / ALPACA_SECRET_KEY not set)", file=sys.stderr)
        return []
    from alpaca.data.historical.news import NewsClient
    from alpaca.data.requests import NewsRequest

    client = NewsClient(api_key, secret_key)
    start = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    # Query in batches of 10 symbols to stay well under query limits
    for i in range(0, len(tickers), 10):
        batch = tickers[i : i + 10]
        try:
            req = NewsRequest(symbols=",".join(batch), start=start, limit=50, sort="desc")
            resp = client.get_news(req)
            items = resp.data.get("news", []) if hasattr(resp, "data") else []
        except Exception as error:
            print(f"warn: Alpaca news batch {batch} skipped: {error}", file=sys.stderr)
            continue
        for item in items:
            headline = str(getattr(item, "headline", "") or "")
            if _MA_RE.search(headline):
                kind = "ma_event"
            elif _SHOCK_RE.search(headline):
                kind = "news_shock"
            else:
                continue
            created = getattr(item, "created_at", None)
            if created is None:
                continue
            day = pd.Timestamp(created).tz_convert("America/New_York").date().isoformat()
            syms = [s.upper() for s in (getattr(item, "symbols", None) or []) if s.upper() in batch]
            if not syms:
                continue
            affects = "|".join(sorted(set(syms)))
            key = (day, kind, affects)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "date": day,
                "kind": kind,
                "affects": affects,
                "label": headline.replace(",", " ")[:120],
            })
    return rows


def _analyst_revision_rows(tickers: list[str] = CATALYST_WATCHLIST) -> list[dict[str, str]]:
    """Fetch major analyst upgrades/downgrades via yfinance (free)."""
    import yfinance as yf

    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for ticker in tickers:
        try:
            df = yf.Ticker(ticker).upgrades_downgrades
        except Exception as error:
            print(f"warn: analyst revisions for {ticker} skipped: {error}", file=sys.stderr)
            continue
        if df is None or df.empty:
            continue
        for stamp, rec in df.iterrows():
            local = pd.Timestamp(stamp)
            if local.year < 2023:
                continue
            action = str(rec.get("Action", "")).lower()
            if action not in ("up", "down", "upgrade", "downgrade"):
                continue
            day = local.date().isoformat()
            key = (day, ticker)
            if key in seen:
                continue
            seen.add(key)
            firm = str(rec.get("Firm", "Analyst")).replace(",", " ")
            to_grade = str(rec.get("ToGrade", "")).replace(",", " ")
            rows.append({
                "date": day,
                "kind": "analyst_revision",
                "affects": ticker,
                "label": f"{ticker} {action} {to_grade} ({firm})"[:100],
            })
    return rows


def _form4_rows(
    days: int = 5,
    max_filings: int = 500,
    min_dollars: float = 50_000.0,
) -> list[dict[str, str]]:
    """Fetch recent EDGAR Form 4 open-market insider buys (code P) into insider_buy event rows."""
    try:
        from trader.market_feeds import fetch_form4_insider_buys

        _, clusters = fetch_form4_insider_buys(
            days=days,
            max_filings=max_filings,
            min_dollars=min_dollars,
            symbols=CATALYST_WATCHLIST,
        )
    except Exception as error:
        print(f"warn: Form 4 scan skipped: {error}", file=sys.stderr)
        return []
    rows: list[dict[str, str]] = []
    for c in clusters:
        if not c.latest_date:
            continue
        who = ", ".join(c.who)
        rows.append({
            "date": c.latest_date,
            "kind": "insider_buy",
            "affects": c.ticker,
            "label": f"{c.ticker} Form 4 ({c.insiders} ins, ${c.total_dollars:,.0f}): {who}"[:120],
        })
    return rows


def build(
    *,
    include_edgar: bool = False,
    include_form4: bool = False,
    include_news: bool = False,
    include_analysts: bool = False,
) -> list[dict[str, str]]:
    rows = []
    for kind, days, label in [
        ("fomc", FOMC, "FOMC decision"), ("cpi", CPI, "CPI"), ("nfp", NFP, "jobs report"), ("pce", PCE, "PCE"),
        ("holiday", HOLIDAYS, "market closed"), ("halfday", HALF_DAYS, "early close"),
    ]:
        rows += [{"date": d, "kind": kind, "affects": "*", "label": label} for d in days]
    rows += [{"date": d, "kind": "supply", "affects": etfs, "label": label} for d, etfs, label in SUPPLY]
    rows += [{"date": d, "kind": "lockup_expiry", "affects": syms, "label": label} for d, syms, label in LOCKUPS]
    rows += [{"date": d, "kind": "ma_event", "affects": syms, "label": label} for d, syms, label in MA_EVENTS]
    rows += _earnings_rows()
    rows += _dividend_rows()
    rows += _treasury_auction_rows()
    if include_edgar:
        rows += _edgar_rows()
    if include_form4:
        rows += _form4_rows()
    if include_news:
        rows += _alpaca_news_rows()
    if include_analysts:
        rows += _analyst_revision_rows()
    return sorted(rows, key=lambda r: (r["date"], r["kind"], r["label"]))


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Build data/events.csv from scheduled + corporate event sources")
    parser.add_argument("--edgar", action="store_true", help="include SEC EDGAR 8-K & SC 13D filings")
    parser.add_argument("--form4", action="store_true", help="include SEC EDGAR Form 4 open-market insider buys")
    parser.add_argument("--news", action="store_true", help="include Alpaca historical catalyst headlines")
    parser.add_argument("--analysts", action="store_true", help="include Yahoo analyst upgrades/downgrades")
    parser.add_argument("--all-feeds", action="store_true", help="enable --edgar, --form4, --news, and --analysts")
    args = parser.parse_args()
    rows = build(
        include_edgar=args.edgar or args.all_feeds,
        include_form4=args.form4 or args.all_feeds,
        include_news=args.news or args.all_feeds,
        include_analysts=args.analysts or args.all_feeds,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "kind", "affects", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} events to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
