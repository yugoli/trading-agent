"""CFTC Traders in Financial Futures (TFF) Leveraged Funds crowding strategies.

Reads cached weekly CFTC TFF history (`data/cftc_tff_history.csv`, populated via
`trader feeds refresh`) with strict Friday 15:30 ET publication lag (`available_date = report_date + 3d`)
and causal trailing 3-year rolling percentiles.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trader.events import bars_symbol
from trader.market_feeds import cftc_series_for_symbol
from trader.strategies._daily import gap_shock_mask, run_positions, session_dates
from trader.strategy import register


def _aligned_cftc_pctile(bars: pd.DataFrame) -> pd.Series:
    """Align causal weekly CFTC 3y percentile onto `bars.index`, or read `CftcPctile` test column."""
    if "CftcPctile" in bars.columns:
        return pd.to_numeric(bars["CftcPctile"], errors="coerce").astype(float)

    sym = bars_symbol(bars)
    if not sym or len(bars) == 0:
        return pd.Series(np.nan, index=bars.index, dtype=float)

    right = cftc_series_for_symbol(sym)
    if right.empty:
        return pd.Series(np.nan, index=bars.index, dtype=float)

    left = pd.DataFrame({"d": pd.to_datetime(session_dates(bars.index)).astype("datetime64[ns]")})
    right = right[["available_date", "pctile_3y"]].copy()
    right["available_date"] = pd.to_datetime(right["available_date"]).astype("datetime64[ns]")
    need_sort = not left["d"].is_monotonic_increasing
    if need_sort:
        left["_pos"] = np.arange(len(bars))
        left = left.sort_values("d", kind="mergesort")

    merged = pd.merge_asof(
        left,
        right[["available_date", "pctile_3y"]],
        left_on="d",
        right_on="available_date",
        direction="backward",
        tolerance=pd.Timedelta(days=14),
    )
    if need_sort:
        merged = merged.sort_values("_pos")

    return pd.Series(merged["pctile_3y"].to_numpy(dtype=float), index=bars.index)


def cftc_crowding_targets(bars: pd.DataFrame, *, filtered: bool = True) -> pd.Series:
    close = bars["Close"]
    pctile = _aligned_cftc_pctile(bars)
    sma100 = close.rolling(100, min_periods=100).mean()
    sma10 = close.rolling(10, min_periods=10).mean()
    hold = (((close > sma100) & (pctile < 90.0)) | ((pctile <= 15.0) & (close > sma10))).fillna(False).to_numpy()
    enter = hold & (~gap_shock_mask(bars) if filtered else True)
    out = run_positions(close.to_numpy(dtype=float), enter, ~hold, None, None)
    return pd.Series(out, index=bars.index, dtype=float)


def cftc_crowding_pair_targets(bars: pd.DataFrame) -> pd.Series:
    close = bars["Close"]
    pctile = _aligned_cftc_pctile(bars)
    sma100 = close.rolling(100, min_periods=100).mean()
    sma10 = close.rolling(10, min_periods=10).mean()
    long_cond = (((close > sma100) & (pctile < 90.0)) | ((pctile <= 15.0) & (close > sma10))).fillna(False).to_numpy()
    short_cond = ((close < sma100) & (pctile >= 85.0)).fillna(False).to_numpy()
    out = np.where(long_cond, 1.0, np.where(short_cond, -1.0, 0.0))
    return pd.Series(out, index=bars.index, dtype=float)


@register(
    "cftc_crowding",
    source="CFTC TFF Leveraged Funds positioning filter (Kang, Rouwenhorst & Tang 2020)",
    timeframe="1d",
    edge="Crowding asymmetry: when hedge-fund futures positioning hits 3-year extremes (>=90th pctile), crowded longs face forced liquidation risk on pullbacks; extreme short crowding (<=15th pctile) fuels short-covering rallies once trend turns above 10d SMA.",
)
def cftc_crowding(bars: pd.DataFrame) -> pd.Series:
    return cftc_crowding_targets(bars)


@register(
    "cftc_crowding_pair",
    source="CFTC TFF Leveraged Funds signed positioning pair (long/inverse ETF)",
    timeframe="1d",
    edge="Two-sided crowding unwind: holds long ETF in uncrowded uptrends or short-crowded rebounds, rotates to inverse ETF when trend breaks below 100d SMA with crowded long futures positioning (>=85th pctile).",
    signed=True,
)
def cftc_crowding_pair(bars: pd.DataFrame) -> pd.Series:
    return cftc_crowding_pair_targets(bars)
