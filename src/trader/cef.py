"""Closed-End Fund (CEF) daily discount-to-NAV loader, cache, and scanner.

Every US CEF in `CEF_UNIVERSE` has >= $2M average daily dollar volume and 10+ years of
daily NAV history on Yahoo Finance under the standard `X<TICKER>X` ticker convention.

Discounts are computed strictly from UNADJUSTED close / UNADJUSTED NAV (`price / nav - 1.0`)
so high CEF distributions (8-12%/yr) do not distort historical discounts, while trading
backtests still use total-return (`auto_adjust=True`) OHLCV bars.

Causality: day `t` NAV is published after market close (~18:00 ET). Computing a signal on bar `t`
close and filling at bar `t+1` open (backtesting.py's contract) has zero lookahead.
"""

from __future__ import annotations

import csv
import datetime as dt
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

CEF_DISCOUNTS_FILE = Path(__file__).resolve().parents[2] / "data" / "cef_discounts.csv"

# 17 liquid taxable US CEFs (ADV >= $2M, verified 10-yr Yahoo X<TICKER>X NAV coverage)
CEF_UNIVERSE: tuple[str, ...] = (
    "PDI", "PTY", "GOF", "UTG", "USA", "UTF", "RQI", "BST", "CSQ",
    "RVT", "EOS", "STK", "ETV", "EVT", "ETG", "THQ", "HTD",
)

# 15 liquid municipal bond CEFs (retail tax-loss / NAV-discount sleeve)
MUNI_CEF_UNIVERSE: tuple[str, ...] = (
    "NAD", "NVG", "NEA", "NZF", "MUA", "MUI", "MVF", "MYD", "MYI",
    "PMF", "PML", "VGM", "VKQ", "VMO", "BLE",
)

ALL_CEF_UNIVERSE: tuple[str, ...] = tuple(dict.fromkeys(CEF_UNIVERSE + MUNI_CEF_UNIVERSE))

MAX_ABS_DISCOUNT = 0.60  # drop obvious single-tick data glitches


class CefError(ValueError):
    pass


def nav_ticker(symbol: str) -> str:
    return f"X{symbol.upper().strip()}X"


def compute_discount_frame(
    prices: pd.DataFrame,
    symbols: Sequence[str] = CEF_UNIVERSE,
) -> pd.DataFrame:
    """Compute clean daily (date, symbol, price, nav, discount) rows from unadjusted close matrix."""
    rows: list[dict[str, object]] = []
    for sym in [s.upper().strip() for s in symbols]:
        nt = nav_ticker(sym)
        if sym not in prices.columns or nt not in prices.columns:
            continue
        pair = pd.DataFrame({"price": prices[sym], "nav": prices[nt]}).dropna()
        if pair.empty:
            continue
        pair = pair[(pair["price"] > 0) & (pair["nav"] > 0)]
        disc = pair["price"] / pair["nav"] - 1.0
        # Filter single-day bad ticks (e.g., stale split adjustment on one leg)
        valid = disc.abs() <= MAX_ABS_DISCOUNT
        pair = pair[valid]
        disc = disc[valid]
        for ts, row in pair.iterrows():
            rows.append(
                {
                    "date": pd.Timestamp(ts).date().isoformat(),
                    "symbol": sym,
                    "price": round(float(row["price"]), 4),
                    "nav": round(float(row["nav"]), 4),
                    "discount": round(float(disc.loc[ts]), 6),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["date", "symbol", "price", "nav", "discount"])
    return pd.DataFrame(rows).sort_values(["symbol", "date"]).reset_index(drop=True)


def refresh_cef_discounts(
    symbols: Sequence[str] = ALL_CEF_UNIVERSE,
    *,
    days: int = 3650,
    path: Path = CEF_DISCOUNTS_FILE,
) -> pd.DataFrame:
    """Download unadjusted CEF market closes and Yahoo X<TICKER>X NAVs and cache to CSV."""
    import yfinance as yf

    syms = tuple(dict.fromkeys(s.upper().strip() for s in symbols))
    tickers = list(syms) + [nav_ticker(s) for s in syms]
    start = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    raw = yf.download(tickers, start=start, auto_adjust=False, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"].copy()
    else:
        closes = raw[["Close"]].copy()
    df = compute_discount_frame(closes, syms)
    if df.empty:
        raise CefError("downloaded zero valid CEF discount rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    load_all_discounts.cache_clear()
    return df


@lru_cache(maxsize=4)
def load_all_discounts(path: Path = CEF_DISCOUNTS_FILE) -> dict[str, pd.Series]:
    """Load cached daily discounts keyed by symbol -> Series indexed by dt.date."""
    if not path.exists():
        return {}
    by_sym: dict[str, list[tuple[dt.date, float]]] = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                sym = row["symbol"].strip().upper()
                day = dt.date.fromisoformat(row["date"].strip())
                disc = float(row["discount"])
            except (KeyError, ValueError):
                continue
            by_sym.setdefault(sym, []).append((day, disc))
    out: dict[str, pd.Series] = {}
    for sym, pairs in by_sym.items():
        pairs.sort(key=lambda item: item[0])
        idx = pd.Index([p[0] for p in pairs], name="date")
        ser = pd.Series([p[1] for p in pairs], index=idx, dtype=float)
        out[sym] = ser[~ser.index.duplicated(keep="last")]
    return out


def discount_series_for(symbol: str, path: Path = CEF_DISCOUNTS_FILE) -> pd.Series:
    table = load_all_discounts(path)
    return table.get(symbol.upper().strip(), pd.Series(dtype=float))


@dataclass(frozen=True)
class CefScanRow:
    symbol: str
    as_of: str
    discount_pct: float
    mean_1y_pct: float
    std_1y_pct: float
    zscore: float
    signal: str  # BUY | WATCH | NEUTRAL | RICH


def scan_cef_discounts(
    path: Path = CEF_DISCOUNTS_FILE,
    *,
    lookback: int = 252,
    entry_z: float = -2.0,
    max_discount: float = -0.02,
) -> list[CefScanRow]:
    """Rank all cached CEFs by current 1-year discount z-score (most oversold first)."""
    table = load_all_discounts(path)
    rows: list[CefScanRow] = []
    for sym, ser in sorted(table.items()):
        if len(ser) < lookback:
            continue
        window = ser.iloc[-lookback:]
        mean = float(window.mean())
        std = float(window.std(ddof=1))
        cur = float(ser.iloc[-1])
        z = (cur - mean) / std if std > 0 else 0.0
        if z < entry_z and cur < max_discount:
            sig = "BUY"
        elif z < entry_z * 0.75 and cur < max_discount:
            sig = "WATCH"
        elif z > 1.5:
            sig = "RICH"
        else:
            sig = "NEUTRAL"
        rows.append(
            CefScanRow(
                symbol=sym,
                as_of=ser.index[-1].isoformat(),
                discount_pct=round(cur * 100.0, 2),
                mean_1y_pct=round(mean * 100.0, 2),
                std_1y_pct=round(std * 100.0, 2),
                zscore=round(z, 2),
                signal=sig,
            )
        )
    return sorted(rows, key=lambda r: r.zscore)


def render_cef_scan(rows: Sequence[CefScanRow]) -> str:
    if not rows:
        return "No cached CEF discount data. Run `trader cef refresh` first."
    lines = [
        f"CEF Discount-to-NAV Scan ({len(rows)} funds, 252d rolling z-score)",
        f"{'Sym':<6} {'AsOf':<12} {'Disc%':>8} {'1yMean%':>9} {'1yStd%':>8} {'Z':>7}  {'Signal'}",
    ]
    for r in rows:
        lines.append(
            f"{r.symbol:<6} {r.as_of:<12} {r.discount_pct:+8.2f} {r.mean_1y_pct:+9.2f} "
            f"{r.std_1y_pct:8.2f} {r.zscore:+7.2f}  {r.signal}"
        )
    return "\n".join(lines)
