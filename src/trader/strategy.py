"""Strategy contract.

A strategy is a pure function: bars -> target position series.

  - input:  OHLCV DataFrame (see trader.bars), never mutated
  - output: Series on the same index, values in [0, 1] = fraction of
            allowed capital to hold AFTER that bar closes (long-only)

The value at bar t may only use data up to and including bar t. Orders fill at
the next bar's open, in both the backtester and the live runner. Porting a
strategy from another repo means rewriting its rules into this one function.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from trader.bars import validate_bars
from trader.sessions import validate_session

SignalFn = Callable[[pd.DataFrame], pd.Series]


class StrategyError(ValueError):
    pass


@dataclass(frozen=True)
class StrategySpec:
    name: str
    source: str  # where the rules came from (repo URL, paper, "builtin")
    timeframe: str  # bar size the rules were designed for, e.g. "5m"
    fn: SignalFn
    edge: str = ""  # why this should make money and who is on the other side
    signed: bool = False  # True: output in [-1, 1], negative = hold the inverse ETF of a pair
    session: str = "rth"  # "rth" (9:30-16:00 ET), "extended" (4:00-20:00), or "23x5" (21:00-20:00)
    limit_order: bool = False  # True: use collared limit orders even during RTH (small-caps / CEFs)
    max_spread_bps: float | None = None  # optional live NBBO bid-ask spread ceiling on entries (bps)


REGISTRY: dict[str, StrategySpec] = {}


def register(
    name: str,
    source: str,
    timeframe: str,
    edge: str,
    signed: bool = False,
    session: str = "rth",
    limit_order: bool = False,
    max_spread_bps: float | None = None,
) -> Callable[[SignalFn], SignalFn]:
    """Register a strategy. `edge` is mandatory: no stated edge, no trade."""
    if not edge.strip():
        raise StrategyError(f"strategy {name!r} must state its edge")
    validate_session(session)
    if max_spread_bps is not None and max_spread_bps <= 0:
        raise StrategyError(f"strategy {name!r}: max_spread_bps must be positive, got {max_spread_bps}")

    def wrap(fn: SignalFn) -> SignalFn:
        if name in REGISTRY:
            raise StrategyError(f"strategy {name!r} already registered")
        REGISTRY[name] = StrategySpec(
            name, source, timeframe, fn, edge, signed, session, limit_order, max_spread_bps
        )
        return fn

    return wrap


def target_positions(spec: StrategySpec, bars: pd.DataFrame) -> pd.Series:
    """Run a strategy and enforce the output contract."""
    validate_bars(bars)
    out = spec.fn(bars.copy())
    if not isinstance(out, pd.Series) or not out.index.equals(bars.index):
        raise StrategyError(f"{spec.name}: output index must match the bars index")
    out = out.astype(float)
    if out.isna().any():
        raise StrategyError(f"{spec.name}: output contains NaN")
    low = -1.0 if spec.signed else 0.0
    if not out.between(low, 1.0).all():
        raise StrategyError(f"{spec.name}: output outside range [{low:g}, 1]")
    return out.rename("target")
