"""Closed-End Fund (CEF) Discount-to-NAV Mean Reversion (long-only, daily bars).

Edge:
  Closed-end funds trade without creation/redemption units and are predominantly held by
  retail investors; multi-billion quant/institutional funds cannot trade them due to small
  capacity ($2M-$50M ADV). When retail panic widens a CEF's discount far below its 1-year
  norm, price reverts toward NAV while the holder earns the distribution yield.

Rules (fixed up front, zero tuning):
  - signal   : daily discount = unadjusted Close / Yahoo NAV (X<SYM>X) - 1.0
  - z-score  : (discount - 252d rolling mean) / 252d rolling std
  - entry    : z < -2.0 AND discount < -2.0% (must actually trade at a discount, not a high premium)
  - exit     : z >= 0.0 (discount reverted to 1y mean) OR held >= 60 sessions
  - causality: day t NAV is published post-close (~18:00 ET); signal on bar t fills at bar t+1 open.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trader.cef import discount_series_for
from trader.events import bars_symbol
from trader.strategy import register

LOOKBACK_DAYS = 252
ENTRY_Z = -2.0
EXIT_Z = 0.0
MAX_DISCOUNT = -0.02  # must trade at least 2% below NAV
MAX_HOLD_SESSIONS = 60


def _aligned_discounts(bars: pd.DataFrame) -> pd.Series:
    """Align daily CEF discount series strictly causally onto `bars.index`."""
    if "Discount" in bars.columns:
        return pd.to_numeric(bars["Discount"], errors="coerce").astype(float)
    sym = bars_symbol(bars)
    if not sym:
        return pd.Series(np.nan, index=bars.index, dtype=float)
    raw = discount_series_for(sym)
    if raw.empty:
        return pd.Series(np.nan, index=bars.index, dtype=float)
    # Map each bar's calendar date to its discount (only past/same-day dates, forward-fill up to 3 trading days)
    bar_dates = pd.Index(bars.index.date)
    # Use a causal merge_asof on calendar dates so we never see any future NAV
    left = pd.DataFrame({"d": pd.to_datetime(bar_dates)})
    right = pd.DataFrame({"d": pd.to_datetime(raw.index), "disc": raw.to_numpy(dtype=float)}).sort_values("d")
    merged = pd.merge_asof(left, right, on="d", direction="backward", tolerance=pd.Timedelta(days=5))
    return pd.Series(merged["disc"].to_numpy(dtype=float), index=bars.index)


@register(
    "cef_discount",
    source="Capacity-constrained retail dislocation: CEF discount-to-NAV 252d z-score mean reversion",
    timeframe="1d",
    edge="Behavioral/structural: retail panic pushes closed-end funds to extreme NAV discounts; institutions cannot arbitrage due to small capacity and no creation/redemption mechanism.",
    limit_order=True,
    max_spread_bps=25.0,
)
def cef_discount(bars: pd.DataFrame) -> pd.Series:
    disc = _aligned_discounts(bars)
    if disc.notna().sum() < LOOKBACK_DAYS:
        return pd.Series(0.0, index=bars.index, dtype=float)

    mean = disc.rolling(LOOKBACK_DAYS, min_periods=LOOKBACK_DAYS).mean()
    std = disc.rolling(LOOKBACK_DAYS, min_periods=LOOKBACK_DAYS).std(ddof=1)
    z = (disc - mean) / std.replace(0.0, np.nan)

    enter = ((z < ENTRY_Z) & (disc < MAX_DISCOUNT)).fillna(False).to_numpy()
    leave = (z >= EXIT_Z).fillna(False).to_numpy()

    targets = np.zeros(len(bars), dtype=float)
    in_position = False
    entry_idx = -1
    for i in range(len(bars)):
        if in_position:
            if leave[i] or (i - entry_idx) >= MAX_HOLD_SESSIONS:
                in_position = False
                entry_idx = -1
        elif enter[i]:
            in_position = True
            entry_idx = i
        targets[i] = 1.0 if in_position else 0.0
    return pd.Series(targets, index=bars.index, dtype=float)
