"""Parameter neighbourhoods for the overfit gate (`overfit_gate.py`).

Each Family rebuilds a registered strategy with its constants exposed as arguments. The strategy
modules stay untouched, so deployed code and its fingerprint do not change; `tests/test_overfit_gate.py`
asserts that `targets(bars, **chosen)` equals the registered strategy bar for bar.
"""

from __future__ import annotations

import datetime as dt
import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from trader import strategies  # noqa: F401  (must load before trader.events/sessions: import cycle)
from trader.events import bars_symbol, load_calendar
from trader.strategies._calendar import intraday_flat_time, next_trading_day
from trader.strategies._daily import (
    earnings_days,
    gap_shock_mask,
    macro_days,
    next_session_hits,
    ref_close,
    run_positions,
    within_sessions,
)
from trader.strategies.bond_month_end import _trading_days_left_in_month
from trader.strategies.turn_of_month import _trading_day_of_month

Params = dict[str, Any]


def _memo(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Event masks depend only on the bars, not on the variant; compute each once per symbol and window."""
    cache: dict[Any, Any] = {}

    def wrapped(bars: pd.DataFrame, *args: Any) -> Any:
        key = (bars_symbol(bars), len(bars), bars.index[0], bars.index[-1], float(bars["Close"].iloc[-1]), args)
        if key not in cache:
            cache[key] = fn(bars, *args)
        return cache[key]

    return wrapped


gap_shock_mask = _memo(gap_shock_mask)
next_session_hits = _memo(next_session_hits)
within_sessions = _memo(within_sessions)
earnings_days = _memo(earnings_days)


@dataclass(frozen=True)
class Family:
    strategy: str
    targets: Callable[..., pd.Series]
    chosen: Params
    grid: dict[str, tuple[Any, ...]]  # full variant matrix = product of these
    universe: tuple[str, ...]  # symbols the idea was screened on; pooled basket for low-frequency PBO
    cost_bps: float
    timeframe: str = "1d"
    history_start: str | None = None  # drop bars before this (e.g. event calendar starts 2016)
    structural: frozenset[str] = field(default_factory=frozenset)  # on/off rules, not part of the plateau test

    def variants(self) -> list[Params]:
        keys = list(self.grid)
        return [dict(zip(keys, combo)) for combo in itertools.product(*self.grid.values())]

    def neighbours(self, chosen: Params) -> list[Params]:
        """One-at-a-time perturbations of each numeric key parameter."""
        return [
            {**chosen, key: value}
            for key, values in self.grid.items()
            if key not in self.structural
            for value in values
            if value != chosen[key]
        ]


def label(params: Params) -> str:
    return ",".join(f"{k}={v}" for k, v in params.items())


# --- orb -------------------------------------------------------------------------------------------

def orb_targets(
    bars: pd.DataFrame, range_min: int = 15, reward: float = 2.0, cutoff_min: int = 120, floor_min: int = 0
) -> pd.Series:
    """`cutoff_min`: no entry on bars starting at/after open+cutoff. `floor_min`: no entry before open+floor
    (an entry decided at a bar's close fills at the next open, so the bar must END at/after the floor)."""
    index = bars.index
    minute = (index.hour * 60 + index.minute).to_numpy() - 570
    high, low, close = (bars[c].to_numpy(dtype=float) for c in ("High", "Low", "Close"))
    out = np.zeros(len(bars))
    day_ids = index.normalize()
    starts = np.flatnonzero(np.r_[True, day_ids[1:] != day_ids[:-1]])
    bar_min = 5
    for a, b in zip(starts, np.r_[starts[1:], len(bars)]):
        m = minute[a:b]
        k = a + int(np.searchsorted(m, range_min))
        if k == a or k == b:
            continue
        top, bottom = high[a:k].max(), low[a:k].min()
        if top <= bottom:
            continue
        flat = intraday_flat_time(index[a], 10)
        exit_min = flat.hour * 60 + flat.minute - 570
        mm, c = minute[k:b], close[k:b]
        hits = np.flatnonzero((mm < cutoff_min) & (mm + bar_min >= floor_min) & (c > top))
        if not len(hits):
            continue
        e = int(hits[0])
        target = c[e] + reward * (top - bottom)
        after = np.flatnonzero((c[e + 1 :] <= bottom) | (c[e + 1 :] >= target) | (mm[e + 1 :] >= exit_min))
        stop = e + 1 + int(after[0]) if len(after) else len(c)
        out[k + e : k + stop] = 1.0
    return pd.Series(out, index=index)


# --- calendar sleeves ------------------------------------------------------------------------------

def bond_targets(bars: pd.DataFrame, window: int = 5, exit_shift: int = 0) -> pd.Series:
    """Hold from `window` trading days before month-end; exit at the last trading day's close shifted by
    `exit_shift` sessions (-1 = a day early, +1 = first session of the new month)."""
    out = np.zeros(len(bars))
    for i, day in enumerate(bars.index.date):
        left = _trading_days_left_in_month(day)
        if max(1, 1 - exit_shift) <= left <= window or (exit_shift > 0 and left == 0):
            out[i] = 1.0
    return pd.Series(out, index=bars.index)


def turn_targets(bars: pd.DataFrame, exit_day: int = 3, entry_shift: int = 0) -> pd.Series:
    """Enter at the close of the last trading day shifted by `entry_shift` sessions; exit at the close of
    trading day `exit_day` of the new month."""
    supply = load_calendar().days(frozenset({"supply"}), bars_symbol(bars))
    out = np.zeros(len(bars))
    in_pos = False
    for i, day in enumerate(bars.index.date):
        left = _trading_days_left_in_month(day)
        nth = _trading_day_of_month(day)
        enter = left == -entry_shift if entry_shift <= 0 else nth == entry_shift
        if enter:
            in_pos = day not in supply
        elif in_pos and exit_day <= nth <= 10:
            in_pos = False
        out[i] = 1.0 if in_pos else 0.0
    return pd.Series(out, index=bars.index)


# --- December compare-clearers that still have code ------------------------------------------------

def macro_ibs_variant(
    bars: pd.DataFrame, enter_ibs: float = 0.15, exit_ibs: float = 0.75, stop: float = 0.04, hold: int = 5
) -> pd.Series:
    close = bars["Close"]
    ibs = ((close - bars["Low"]) / (bars["High"] - bars["Low"]).replace(0, np.nan)).fillna(0.5)
    enter = ((ibs < enter_ibs) & (close < close.shift(1))).to_numpy().copy()
    enter &= ~next_session_hits(bars, macro_days()) & ~gap_shock_mask(bars)
    return pd.Series(run_positions(close.to_numpy(), enter, (ibs > exit_ibs).to_numpy(), stop, hold), index=bars.index)


def nagel_variant(
    bars: pd.DataFrame, lookback: int = 5, drop: float = 0.05, vol_q: float = 0.70, hold: int = 5
) -> pd.Series:
    spy = ref_close(bars, "SPY")
    if spy is None:
        return pd.Series(0.0, index=bars.index)
    close = bars["Close"]
    rv = np.log(spy).diff().rolling(20).std()
    hi_vol = rv > rv.rolling(252, min_periods=126).quantile(vol_q)
    enter = (close.pct_change(lookback) < -drop) & hi_vol & (close > 0.9 * close.rolling(200).mean())
    enter = enter.fillna(False).to_numpy().copy() & ~within_sessions(bars, earnings_days(bars), 2)
    return pd.Series(run_positions(close.to_numpy(), enter, np.zeros(len(bars), bool), 0.06, hold), index=bars.index)


def corr_variant(
    bars: pd.DataFrame, slow: int = 200, fast: int = 50, corr_days: int = 63, corr_cap: float = 0.2
) -> pd.Series:
    tlt = ref_close(bars, "TLT")
    if tlt is None:
        return pd.Series(0.0, index=bars.index)
    close = bars["Close"]
    corr = close.pct_change().rolling(corr_days).corr(tlt.pct_change())
    hold = (close > close.rolling(slow).mean()) & ((corr <= corr_cap) | (close > close.rolling(fast).mean()))
    hold = hold.fillna(False).to_numpy()
    return pd.Series(
        run_positions(close.to_numpy(), hold & ~gap_shock_mask(bars), ~hold, None, None), index=bars.index
    )


_CORE = ("SPY", "QQQ", "IWM", "DIA", "TLT", "IEF", "GLD", "XLK", "XLF", "XLE", "XLV", "XLI", "XLU", "SMH")
_SECTORS = ("XLK", "XLF", "XLE", "XLV", "XLI", "XLU", "XLY", "XLP", "XLB", "XLRE", "XLC", "SMH", "XBI", "KRE", "XHB", "ITB", "ARKK")
_MACRO = ("TLT", "IEF", "SHY", "HYG", "LQD", "GLD", "SLV", "USO", "UNG", "UUP", "EEM", "EFA", "FXI", "EWJ")


def _union(*groups: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(s for g in groups for s in g))


FAMILIES: dict[str, Family] = {
    f.strategy: f
    for f in (
        Family(
            "orb", orb_targets, {"range_min": 15, "reward": 2.0, "cutoff_min": 120, "floor_min": 0},
            {"range_min": (10, 15, 20), "reward": (1.5, 2.0, 2.5), "cutoff_min": (90, 120, 150), "floor_min": (0, 30)},
            ("TSLA",), 5.0, timeframe="5m", structural=frozenset({"floor_min"}),
        ),
        Family(
            "bond_month_end", bond_targets, {"window": 5, "exit_shift": 0},
            {"window": (4, 5, 6), "exit_shift": (-1, 0, 1)},
            ("PDI", "PTY", "NAD", "NEA", "NVG", "NZF"), 10.0,
        ),
        Family(
            "turn_of_month", turn_targets, {"exit_day": 3, "entry_shift": 0},
            {"exit_day": (2, 3, 4), "entry_shift": (-1, 0, 1)}, _CORE, 5.0,
        ),
        Family(
            "macro_ibs_daily", macro_ibs_variant, {"enter_ibs": 0.15, "exit_ibs": 0.75, "stop": 0.04, "hold": 5},
            {"enter_ibs": (0.11, 0.15, 0.19), "exit_ibs": (0.6, 0.75, 0.9), "stop": (0.03, 0.04, 0.05), "hold": (4, 5, 6)},
            _union(_MACRO, _CORE), 5.0, history_start="2016-01-04",
        ),
        Family(
            "nagel_sector_reversal", nagel_variant, {"lookback": 5, "drop": 0.05, "vol_q": 0.70, "hold": 5},
            {"lookback": (4, 5, 6), "drop": (0.0375, 0.05, 0.0625), "vol_q": (0.56, 0.70, 0.84), "hold": (4, 5, 6)},
            _union(_SECTORS, _CORE), 5.0, history_start="2016-01-04",
        ),
        Family(
            "stockbond_corr_trend", corr_variant, {"slow": 200, "fast": 50, "corr_days": 63, "corr_cap": 0.2},
            {"slow": (150, 200, 250), "fast": (38, 50, 62), "corr_days": (47, 63, 79), "corr_cap": (0.15, 0.2, 0.25)},
            _CORE, 5.0, history_start="2013-06-03",  # TLT reference closes start in 2013
        ),
    )
}
