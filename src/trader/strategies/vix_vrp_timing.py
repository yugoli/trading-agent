"""Cboe VIX term-structure and Variance Risk Premium (VRP) daily strategies.

All three strategies read cached Cboe historical CSVs (`data/vix_term_history.csv`, populated via
`trader feeds refresh`) with zero network calls during backtests or live bar evaluation, and align
values causally by calendar date (`pd.merge_asof(..., direction="backward")`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trader.market_feeds import _vix_align_frame
from trader.strategies._daily import (
    gap_shock_mask,
    macro_days,
    next_session_hits,
    run_positions,
    session_dates,
)
from trader.strategy import register


def _aligned_vix_frame(bars: pd.DataFrame) -> pd.DataFrame:
    """Align cached Cboe VIX/VIX3M/VIX9D series causally onto `bars.index`, or read test columns."""
    cols = ("Vix", "Vix3mRatio", "Vix9dRatio")
    if any(c in bars.columns for c in cols):
        return pd.DataFrame(
            {
                c: pd.to_numeric(bars[c], errors="coerce").astype(float)
                if c in bars.columns
                else pd.Series(np.nan, index=bars.index, dtype=float)
                for c in cols
            },
            index=bars.index,
        )

    if len(bars) == 0:
        return pd.DataFrame({c: np.nan for c in cols}, index=bars.index, dtype=float)

    right = _vix_align_frame()
    if right.empty:
        return pd.DataFrame({c: np.nan for c in cols}, index=bars.index, dtype=float)

    left = pd.DataFrame({"d": pd.to_datetime(session_dates(bars.index)).astype("datetime64[ns]")})
    need_sort = not left["d"].is_monotonic_increasing
    if need_sort:
        left["_pos"] = np.arange(len(bars))
        left = left.sort_values("d", kind="mergesort")

    merged = pd.merge_asof(left, right, on="d", direction="backward", tolerance=pd.Timedelta(days=5))
    if need_sort:
        merged = merged.sort_values("_pos")

    return pd.DataFrame(
        {
            "Vix": merged["VIX"].to_numpy(dtype=float),
            "Vix3mRatio": merged["ratio_vix_3m"].to_numpy(dtype=float),
            "Vix9dRatio": merged["ratio_9d_vix"].to_numpy(dtype=float),
        },
        index=bars.index,
    )


def _variance_risk_premium(close: pd.Series, vix: pd.Series) -> pd.Series:
    iv2 = (vix / 100.0) ** 2
    prev = close.shift(1).where(close.shift(1) > 0)
    log_ret = np.log(close.where(close > 0) / prev)
    rv2 = (log_ret ** 2).rolling(21, min_periods=21).mean() * 252.0
    return iv2 - rv2


def vix_vrp_targets(bars: pd.DataFrame, *, filtered: bool = True) -> pd.Series:
    vf = _aligned_vix_frame(bars)
    close = bars["Close"]
    vrp = _variance_risk_premium(close, vf["Vix"])
    hold = ((vf["Vix3mRatio"] <= 1.0) & (vrp > 0.0)).fillna(False).to_numpy()
    enter = hold & (~gap_shock_mask(bars) if filtered else True)
    out = run_positions(close.to_numpy(dtype=float), enter, ~hold, None, None)
    return pd.Series(out, index=bars.index, dtype=float)


def vix_term_reversion_targets(bars: pd.DataFrame, *, filtered: bool = True) -> pd.Series:
    vf = _aligned_vix_frame(bars)
    close = bars["Close"]
    ratio_9d = vf["Vix9dRatio"]
    enter = ((ratio_9d > 1.0) & (close < close.shift(1)) & (vf["Vix"] < 35.0)).fillna(False).to_numpy()
    if filtered:
        enter = enter & ~next_session_hits(bars, macro_days()) & ~gap_shock_mask(bars)
    leave = ((ratio_9d < 0.95) | (close > bars["High"].shift(1))).fillna(False).to_numpy()
    out = run_positions(close.to_numpy(dtype=float), enter, leave, 0.04, 5)
    return pd.Series(out, index=bars.index, dtype=float)


def vix_term_pair_targets(bars: pd.DataFrame) -> pd.Series:
    vf = _aligned_vix_frame(bars)
    close = bars["Close"]
    vrp = _variance_risk_premium(close, vf["Vix"])
    ratio_3m = vf["Vix3mRatio"]
    long_cond = ((ratio_3m <= 0.98) & (vrp > 0.0)).fillna(False).to_numpy()
    short_cond = (ratio_3m > 1.03).fillna(False).to_numpy()
    out = np.where(long_cond, 1.0, np.where(short_cond, -1.0, 0.0))
    return pd.Series(out, index=bars.index, dtype=float)


@register(
    "vix_vrp_timing",
    source="Bollerslev, Tauchen & Zhou (2009) VRP + Cboe VIX/VIX3M contango filter",
    timeframe="1d",
    edge="Volatility risk premium: when option-implied variance exceeds 21d realized variance and the VIX/VIX3M curve is in contango, variance hedgers overpay for protection and equity risk premia are high. Breaks in sudden vol-expansion crashes.",
)
def vix_vrp_timing(bars: pd.DataFrame) -> pd.Series:
    return vix_vrp_targets(bars)


@register(
    "vix_term_reversion",
    source="Cboe VIX9D/VIX short-end term-structure overshoot mean reversion",
    timeframe="1d",
    edge="Hedger panic flush: when 9-day implied vol exceeds 30-day VIX on a down day below panic levels (VIX < 35), short-dated protection demand overshoots and mean-reverts over 1-5 sessions. Breaks if macro/crash regime escalates past VIX 35.",
)
def vix_term_reversion(bars: pd.DataFrame) -> pd.Series:
    return vix_term_reversion_targets(bars)


@register(
    "vix_term_pair",
    source="Cboe VIX/VIX3M regime + Bollerslev VRP signed pair timing (long/inverse ETF)",
    timeframe="1d",
    edge="Regime transfer: vol sellers earn equity drift during contango + positive VRP, while front-end backwardation (VIX/VIX3M > 1.03) coincides with forced deleveraging and negative equity drift. Whipsaws in flat choppy backwardation.",
    signed=True,
)
def vix_term_pair(bars: pd.DataFrame) -> pd.Series:
    return vix_term_pair_targets(bars)
