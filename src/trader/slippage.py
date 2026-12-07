"""Paper fill slippage audit: compare real broker fills against backtest assumptions.

Positive slippage (bps) always means worse execution than reference:
  - buy:  paid MORE than reference price -> (fill / ref - 1) * 10_000
  - sell: received LESS than reference price -> (1 - fill / ref) * 10_000
Negative slippage means price improvement.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SlippageRecord:
    order_id: str
    ts: str
    symbol: str
    strategy: str
    side: str
    bar_ts: str | None
    signal_price: float | None
    bar_open: float | None
    fill_price: float | None
    filled_qty: float | None
    fill_ts: str | None
    slip_vs_signal_bps: float | None
    slip_vs_open_bps: float | None


@dataclass(frozen=True)
class SlippageSummary:
    count: int
    mean_bps: float
    median_bps: float
    std_bps: float
    ci95_bps: float
    min_bps: float
    max_bps: float
    assumed_bps: float
    exceeds_assumed: bool


def slippage_bps(side: str, ref_price: float, fill_price: float) -> float:
    """Adverse execution cost in basis points (positive = worse than reference)."""
    if side not in ("buy", "sell"):
        raise ValueError(f"invalid side {side!r}; expected 'buy' or 'sell'")
    if ref_price <= 0 or fill_price <= 0:
        raise ValueError(f"prices must be positive, got ref={ref_price}, fill={fill_price}")
    if side == "buy":
        return (fill_price / ref_price - 1.0) * 10_000.0
    return (1.0 - fill_price / ref_price) * 10_000.0


def summarize(values: Sequence[float], assumed_bps: float = 5.0) -> SlippageSummary | None:
    clean = [float(v) for v in values if v is not None and not math.isnan(v)]
    if not clean:
        return None
    arr = np.asarray(clean, dtype=float)
    n = len(arr)
    mean = float(arr.mean())
    median = float(np.median(arr))
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return SlippageSummary(
        count=n,
        mean_bps=round(mean, 2),
        median_bps=round(median, 2),
        std_bps=round(std, 2),
        ci95_bps=round(ci95, 2),
        min_bps=round(float(arr.min()), 2),
        max_bps=round(float(arr.max()), 2),
        assumed_bps=assumed_bps,
        exceeds_assumed=mean > assumed_bps,
    )


def _fmt_px(val: float | None) -> str:
    return f"{val:.2f}" if val is not None else "-"


def _fmt_bp(val: float | None) -> str:
    return f"{val:+.1f}" if val is not None else "-"


def render_slippage_report(records: Sequence[SlippageRecord], assumed_bps: float = 5.0) -> str:
    filled = [r for r in records if r.fill_price is not None]
    if not filled:
        return "No reconciled paper fills yet. Run with --reconcile to fetch filled orders from Alpaca."

    lines = [
        f"Paper slippage audit (positive = worse than reference; backtest assumption = {assumed_bps:g} bps/side)",
        "",
        f"{'Time (UTC)':<20} {'Sym':<6} {'Strategy':<18} {'Side':<5} {'SigPx':>8} {'BarOpen':>8} {'FillPx':>8} {'vsSig':>7} {'vsOpen':>7}",
    ]
    for r in filled:
        t = (r.fill_ts or r.ts)[:19].replace("T", " ")
        lines.append(
            f"{t:<20} {r.symbol:<6} {r.strategy:<18} {r.side:<5} "
            f"{_fmt_px(r.signal_price):>8} {_fmt_px(r.bar_open):>8} {_fmt_px(r.fill_price):>8} "
            f"{_fmt_bp(r.slip_vs_signal_bps):>7} {_fmt_bp(r.slip_vs_open_bps):>7}"
        )

    vs_open = [r.slip_vs_open_bps for r in filled if r.slip_vs_open_bps is not None]
    vs_sig = [r.slip_vs_signal_bps for r in filled if r.slip_vs_signal_bps is not None]

    lines.append("")
    for label, vals in (("vs next-bar open (backtest model)", vs_open), ("vs signal bar close", vs_sig)):
        s = summarize(vals, assumed_bps=assumed_bps)
        if s is None:
            continue
        flag = "  [EXCEEDS ASSUMED]" if s.exceeds_assumed else "  [OK]"
        lines.append(
            f"Summary {label}: n={s.count}  mean={s.mean_bps:+.1f} bp  median={s.median_bps:+.1f} bp  "
            f"std={s.std_bps:.1f}  95%CI=±{s.ci95_bps:.1f}  range=[{s.min_bps:+.1f}, {s.max_bps:+.1f}]{flag}"
        )

    # Breakdown by strategy (prefer vs_open, fall back to vs_signal)
    by_strat: dict[str, list[float]] = defaultdict(list)
    by_side: dict[str, list[float]] = defaultdict(list)
    for r in filled:
        val = r.slip_vs_open_bps if r.slip_vs_open_bps is not None else r.slip_vs_signal_bps
        if val is not None:
            by_strat[r.strategy].append(val)
            by_side[r.side].append(val)

    if by_side:
        lines.append("")
        lines.append("By side:")
        for side, vals in sorted(by_side.items()):
            s = summarize(vals, assumed_bps=assumed_bps)
            if s:
                lines.append(f"  {side:<6} n={s.count:<3} mean={s.mean_bps:+.1f} bp  median={s.median_bps:+.1f} bp")

    if by_strat:
        lines.append("By strategy:")
        for strat, vals in sorted(by_strat.items()):
            s = summarize(vals, assumed_bps=assumed_bps)
            if s:
                flag = "  [EXCEEDS]" if s.exceeds_assumed else ""
                lines.append(f"  {strat:<18} n={s.count:<3} mean={s.mean_bps:+.1f} bp  median={s.median_bps:+.1f} bp{flag}")

    return "\n".join(lines)


def _extract_bar_open(bars: pd.DataFrame | None, ref_ts: pd.Timestamp) -> float | None:
    """Find the open of the first 1m bar at or immediately after `ref_ts` (within 2 minutes)."""
    if bars is None or bars.empty:
        return None
    ts = ref_ts
    if bars.index.tz is not None:
        ts = ts.tz_convert(bars.index.tz) if ts.tz is not None else ts.tz_localize(bars.index.tz)
    elif ts.tz is not None:
        ts = ts.tz_localize(None)
    window = bars[(bars.index >= ts) & (bars.index < ts + pd.Timedelta(minutes=2))]
    if not window.empty:
        return float(window["Open"].iloc[0])
    # Fall back to the bar containing ref_ts if submitted mid-minute
    floor = ts.floor("1min")
    window = bars[(bars.index >= floor) & (bars.index < floor + pd.Timedelta(minutes=2))]
    return float(window["Open"].iloc[0]) if not window.empty else None


def reconcile_fills(
    journal: Any,
    client: Any,
    bar_loader: Callable[[str, pd.Timestamp], pd.DataFrame | None] | None = None,
) -> int:
    """Fetch actual fill prices for unreconciled paper orders and store slippage in journal."""
    pending = journal.unreconciled_orders()
    updated = 0
    for row in pending:
        order_id = row["order_id"]
        try:
            order = client.get_order_by_id(order_id)
        except Exception:
            continue
        avg_px = getattr(order, "filled_avg_price", None)
        qty = getattr(order, "filled_qty", None)
        if avg_px is None or qty is None or float(qty) <= 0:
            continue
        fill_price = float(avg_px)
        filled_qty = float(qty)
        filled_at = getattr(order, "filled_at", None)
        fill_ts = filled_at.isoformat() if filled_at is not None and hasattr(filled_at, "isoformat") else (
            str(filled_at) if filled_at is not None else row["ts"]
        )

        bar_open = row.get("bar_open")
        if bar_open is None and bar_loader is not None:
            ref_ts_raw = row.get("bar_ts") or row["ts"]
            try:
                ref_ts = pd.Timestamp(ref_ts_raw)
                bars = bar_loader(row["symbol"], ref_ts)
                bar_open = _extract_bar_open(bars, ref_ts)
            except Exception:
                bar_open = None

        journal.upsert_fill(
            order_id=order_id,
            ts=row["ts"],
            symbol=row["symbol"],
            strategy=row["strategy"],
            side=row["side"],
            fill_price=fill_price,
            filled_qty=filled_qty,
            fill_ts=fill_ts,
            bar_ts=row.get("bar_ts"),
            signal_price=row.get("signal_price"),
            bar_open=bar_open,
        )
        updated += 1
    return updated
