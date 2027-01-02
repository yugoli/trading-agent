"""Microstructure risk gauges from 1-minute bars and the top-of-book quote (proxies; no depth data).

Gauges only ever shrink, reroute or skip an entry a strategy already wants. They never create one and
never touch an exit. `config/microstructure.json` mode:
  - "observe": compute and journal every gauge and the action it WOULD take; orders are unchanged
  - "enforce": entries obey the action
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MICRO_RULES_PATH = Path("config/microstructure.json")
BUCKET = pd.Timedelta("5min")
SKIP_FLAGS = frozenset({"spread_cap", "no_quote", "amihud", "feed_gap", "no_bar", "no_history"})


@dataclass(frozen=True)
class Gauges:
    spread_bps: float | None
    amihud_ratio: float | None  # |ret| / $volume of the decision bar over its 20d median
    rv_ratio: float | None  # 5m realized vol over the 20d median of the same clock bucket
    volume_z: float | None  # volume against the same clock bucket over 20d
    vwap: float | None  # session VWAP up to the decision
    flags: tuple[str, ...]
    stress: float
    size_mult: float  # 0 = skip
    action: str  # "enter" | "reduce" | "skip"


def load_micro_rules(path: Path = MICRO_RULES_PATH) -> dict[str, Any]:
    rules = json.loads(path.read_text())
    if rules["mode"] not in ("observe", "enforce"):
        raise ValueError(f"{path}: mode must be observe or enforce, got {rules['mode']!r}")
    return rules


def spread_cap(symbol: str, rules: dict[str, Any], is_fund: bool, strategy_cap: float | None = None) -> float:
    """50 bps for CEFs and thin ETFs, 15 bps for stocks and core ETFs; a tighter strategy cap wins."""
    liquid = not is_fund or symbol.upper() in rules["liquid_etfs"]
    cap = float(rules["spread_cap_bps"]["liquid" if liquid else "fund"])
    return min(cap, strategy_cap) if strategy_cap is not None else cap


def five_minute_stats(minutes: pd.DataFrame) -> pd.DataFrame:
    """Per 5m bucket: return, dollar volume, volume, realized vol from 1m log returns, Amihud illiquidity."""
    close = minutes["Close"]
    bucket = minutes.index.floor(BUCKET)
    grouped = minutes.groupby(bucket)
    first, last = grouped["Open"].first(), grouped["Close"].last()
    step = np.log(close).diff().where(pd.Series(bucket, index=minutes.index).diff() == pd.Timedelta(0), np.log(close / minutes["Open"]))
    out = pd.DataFrame({
        "ret": last / first - 1.0,
        "volume": grouped["Volume"].sum(),
        "dollar": (close * minutes["Volume"]).groupby(bucket).sum(),
        "rv": np.sqrt((step**2).groupby(bucket).sum()),
    })
    out["amihud"] = out["ret"].abs() / out["dollar"].where(out["dollar"] > 0)
    return out


def compute_gauges(
    minutes: pd.DataFrame,
    closed_at: pd.Timestamp,
    spread_bps: float | None,
    cap_bps: float,
    rules: dict[str, Any],
    gaps: Sequence[tuple[pd.Timestamp, pd.Timestamp]] = (),
    bar_start: pd.Timestamp | None = None,
) -> Gauges:
    """Gauges for the last complete 5m bucket before `closed_at`, using only minutes before `closed_at`.

    `gaps` are (first, last) missing stream minutes; one overlapping the decision bar
    (`bar_start`..`closed_at`) means the signal itself may rest on absent data.
    """
    start = closed_at.floor(BUCKET) - BUCKET
    past = minutes[minutes.index < closed_at]
    flags: list[str] = []
    amihud = rv = z = vwap = None

    today = past[past.index.normalize() == closed_at.normalize()]
    if today["Volume"].sum() > 0:
        typical = (today["High"] + today["Low"] + today["Close"]) / 3.0
        vwap = float((typical * today["Volume"]).sum() / today["Volume"].sum())

    stats = five_minute_stats(past) if len(past) else pd.DataFrame()
    if start not in stats.index:
        flags.append("no_bar")
    else:
        now = stats.loc[start]
        before = stats[stats.index.normalize() < start.normalize()]
        days = before.index.normalize().unique()[-int(rules["lookback_days"]):]
        before = before[before.index.normalize().isin(days)]
        same = before[before.index.time == start.time()]
        if len(same) < rules["min_lookback_days"]:
            flags.append("no_history")
        else:
            typical_amihud = float(before["amihud"].median())
            if typical_amihud > 0 and np.isfinite(now["amihud"]):
                amihud = float(now["amihud"] / typical_amihud)
            typical_rv = float(same["rv"].median())
            if typical_rv > 0:
                rv = float(now["rv"] / typical_rv)
            spread_of_volume = float(same["volume"].std(ddof=1))
            if spread_of_volume > 0:
                z = float((now["volume"] - same["volume"].mean()) / spread_of_volume)

    if spread_bps is None:
        flags.append("no_quote")
    elif spread_bps > cap_bps:
        flags.append("spread_cap")
    if amihud is not None and amihud > rules["amihud_flag"]:
        flags.append("amihud")
    if rv is not None and rv > rules["rv_flag"]:
        flags.append("high_rv")
    if z is not None and z < rules["volume_z_flag"]:
        flags.append("low_volume")
    lo = bar_start if bar_start is not None else start
    if any(first < closed_at and last >= lo for first, last in gaps):
        flags.append("feed_gap")

    # Zero at the flag thresholds and rising from there, so an unflagged bar always trades full size.
    stress = max(0.0, (rv or 0.0) / rules["rv_flag"] - 1.0) + max(0.0, rules["volume_z_flag"] - (z if z is not None else 0.0))
    mult = 1.0 / (1.0 + stress)
    if SKIP_FLAGS & set(flags) or mult < rules["min_size_mult"]:
        mult = 0.0
    action = "skip" if mult == 0.0 else ("reduce" if mult < 1.0 else "enter")
    return Gauges(spread_bps, amihud, rv, z, vwap, tuple(flags), round(stress, 4), round(mult, 4), action)


def entry_limit(notional_usd: float, mid: float, collar_bps: float) -> tuple[float, float]:
    """(qty, limit price) for a buy at the midpoint plus a collar. Fractional quantity, because small
    sleeves cannot afford a whole share."""
    if mid <= 0:
        raise ValueError(f"midpoint must be positive, got {mid}")
    price = round(mid * (1.0 + collar_bps / 10_000.0), 2)
    qty = int(notional_usd / price * 10_000) / 10_000
    if qty <= 0:
        raise ValueError(f"notional ${notional_usd:.2f} too small at ${price:.2f}")
    return qty, price
