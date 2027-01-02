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


TERMINAL_UNFILLED_STATUSES = frozenset({"canceled", "cancelled", "expired", "rejected"})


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
    order_status: str | None = None
    order_type: str | None = None
    limit_price: float | None = None
    followup_price: float | None = None
    missed_move_bps: float | None = None
    arrival_mid: float | None = None  # quote midpoint when the order was sent
    slip_vs_mid_bps: float | None = None


@dataclass(frozen=True)
class FillRateSummary:
    """Fill rate & unfilled limit-order adverse selection summary."""

    submitted: int
    filled: int
    unfilled_terminal: int
    pending: int
    fill_rate_pct: float
    missed_n: int
    mean_missed_bps: float | None
    median_missed_bps: float | None
    adverse_selection_flag: bool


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


def missed_move_bps(side: str, ref_price: float, followup_price: float) -> float:
    """Adverse selection on an unfilled order in bps (positive = price ran away, missed a winner).

    Same sign convention as `slippage_bps`: positive is worse for the strategy.
      - unfilled buy:  followup > ref -> missed upside (+bps)
      - unfilled sell: followup < ref -> failed to exit before a drop (+bps)
    """
    return slippage_bps(side, ref_price, followup_price)


def summarize_fill_rate(records: Sequence[SlippageRecord]) -> FillRateSummary | None:
    if not records:
        return None
    filled = sum(1 for r in records if r.fill_price is not None)
    unfilled = [
        r for r in records
        if r.fill_price is None and (r.order_status or "").lower() in TERMINAL_UNFILLED_STATUSES
    ]
    pending = len(records) - filled - len(unfilled)
    resolved = filled + len(unfilled)
    fill_rate = (filled / resolved * 100.0) if resolved > 0 else 0.0
    missed_vals = [
        float(r.missed_move_bps)
        for r in unfilled
        if r.missed_move_bps is not None and not math.isnan(float(r.missed_move_bps))
    ]
    mean_m = round(float(np.mean(missed_vals)), 2) if missed_vals else None
    med_m = round(float(np.median(missed_vals)), 2) if missed_vals else None
    return FillRateSummary(
        submitted=len(records),
        filled=filled,
        unfilled_terminal=len(unfilled),
        pending=pending,
        fill_rate_pct=round(fill_rate, 1),
        missed_n=len(missed_vals),
        mean_missed_bps=mean_m,
        median_missed_bps=med_m,
        adverse_selection_flag=bool(len(unfilled) > 0 and mean_m is not None and mean_m > 0.0),
    )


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
    unfilled = [
        r for r in records
        if r.fill_price is None and (r.order_status or "").lower() in TERMINAL_UNFILLED_STATUSES
    ]
    if not filled and not unfilled:
        return "No reconciled paper fills yet. Run with --reconcile to fetch filled orders from Alpaca."

    lines = [
        f"Paper slippage audit (positive = worse than reference; backtest assumption = {assumed_bps:g} bps/side)",
        "",
    ]
    if filled:
        lines.append(
            f"{'Time (UTC)':<20} {'Sym':<6} {'Strategy':<18} {'Side':<5} {'SigPx':>8} {'BarOpen':>8} {'FillPx':>8} {'vsSig':>7} {'vsOpen':>7}"
        )
        for r in filled:
            t = (r.fill_ts or r.ts)[:19].replace("T", " ")
            lines.append(
                f"{t:<20} {r.symbol:<6} {r.strategy:<18} {r.side:<5} "
                f"{_fmt_px(r.signal_price):>8} {_fmt_px(r.bar_open):>8} {_fmt_px(r.fill_price):>8} "
                f"{_fmt_bp(r.slip_vs_signal_bps):>7} {_fmt_bp(r.slip_vs_open_bps):>7}"
            )

        vs_open = [r.slip_vs_open_bps for r in filled if r.slip_vs_open_bps is not None]
        vs_sig = [r.slip_vs_signal_bps for r in filled if r.slip_vs_signal_bps is not None]
        vs_mid = [r.slip_vs_mid_bps for r in filled if r.slip_vs_mid_bps is not None]

        lines.append("")
        for label, vals in (("vs next-bar open (backtest model)", vs_open), ("vs signal bar close", vs_sig), ("vs arrival midpoint", vs_mid)):
            s = summarize(vals, assumed_bps=assumed_bps)
            if s is None:
                continue
            flag = "  [EXCEEDS ASSUMED]" if s.exceeds_assumed else "  [OK]"
            lines.append(
                f"Summary {label}: n={s.count}  mean={s.mean_bps:+.1f} bp  median={s.median_bps:+.1f} bp  "
                f"std={s.std_bps:.1f}  95%CI=±{s.ci95_bps:.1f}  range=[{s.min_bps:+.1f}, {s.max_bps:+.1f}]{flag}"
            )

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

    fr = summarize_fill_rate(records)
    if fr is not None and (fr.unfilled_terminal > 0 or any((r.order_type or "").lower() == "limit" for r in records)):
        lines.append("")
        missed_str = ""
        if fr.mean_missed_bps is not None:
            flag = "  [ADVERSE SELECTION]" if fr.adverse_selection_flag else "  [OK]"
            missed_str = f" | missed-move mean={fr.mean_missed_bps:+.1f} bp med={fr.median_missed_bps:+.1f} bp (n={fr.missed_n}){flag}"
        lines.append(
            f"Fill rate & unfilled orders: {fr.filled}/{fr.filled + fr.unfilled_terminal} ({fr.fill_rate_pct:.1f}%) "
            f"| unfilled={fr.unfilled_terminal} pending={fr.pending}{missed_str}"
        )
        if unfilled:
            lines.append(
                f"  {'Time (UTC)':<20} {'Sym':<6} {'Strategy':<18} {'Side':<5} {'Status':<9} {'LimitPx':>8} {'FollowPx':>8} {'Missed':>7}"
            )
            for r in unfilled:
                t = r.ts[:19].replace("T", " ")
                lines.append(
                    f"  {t:<20} {r.symbol:<6} {r.strategy:<18} {r.side:<5} {(r.order_status or '-'):<9} "
                    f"{_fmt_px(r.limit_price or r.signal_price):>8} {_fmt_px(r.followup_price):>8} {_fmt_bp(r.missed_move_bps):>7}"
                )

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


def _extract_followup_close(bars: pd.DataFrame | None, ref_ts: pd.Timestamp) -> float | None:
    """Same-session close (or next bar within 24h) after an unfilled DAY order to measure missed move."""
    if bars is None or bars.empty:
        return None
    ts = ref_ts
    if bars.index.tz is not None:
        ts = ts.tz_convert(bars.index.tz) if ts.tz is not None else ts.tz_localize(bars.index.tz)
    elif ts.tz is not None:
        ts = ts.tz_localize(None)
    same_day = bars[(bars.index > ts) & (bars.index.normalize() == ts.normalize())]
    if not same_day.empty:
        return float(same_day["Close"].iloc[-1])
    next_24h = bars[(bars.index > ts) & (bars.index <= ts + pd.Timedelta(hours=24))]
    if not next_24h.empty:
        return float(next_24h["Close"].iloc[-1])
    return None


def _clean_enum(value: object) -> str | None:
    if value is None:
        return None
    raw = str(getattr(value, "value", value)).strip().lower()
    if "." in raw:
        raw = raw.split(".")[-1]
    return raw or None


def reconcile_fills(
    journal: Any,
    client: Any,
    bar_loader: Callable[[str, pd.Timestamp], pd.DataFrame | None] | None = None,
) -> int:
    """Fetch actual fills and terminal unfilled statuses (canceled/expired/rejected) from Alpaca."""
    pending = journal.unreconciled_orders()
    updated = 0
    for row in pending:
        order_id = row["order_id"]
        try:
            order = client.get_order_by_id(order_id)
        except Exception:
            continue
        status = _clean_enum(getattr(order, "status", None))
        order_type = _clean_enum(getattr(order, "order_type", None) or getattr(order, "type", None)) or row.get("order_type")
        lim_raw = getattr(order, "limit_price", None)
        limit_price = float(lim_raw) if lim_raw is not None else row.get("limit_price")

        avg_px = getattr(order, "filled_avg_price", None)
        qty = getattr(order, "filled_qty", None)
        has_fill = avg_px is not None and qty is not None and float(qty) > 0

        ref_ts_raw = row.get("bar_ts") or row["ts"]
        bars: pd.DataFrame | None = None
        if bar_loader is not None:
            try:
                bars = bar_loader(row["symbol"], pd.Timestamp(ref_ts_raw))
            except Exception:
                bars = None

        if has_fill:
            fill_price = float(avg_px)
            filled_qty = float(qty)
            filled_at = getattr(order, "filled_at", None)
            fill_ts = filled_at.isoformat() if filled_at is not None and hasattr(filled_at, "isoformat") else (
                str(filled_at) if filled_at is not None else row["ts"]
            )
            bar_open = row.get("bar_open")
            if bar_open is None and bars is not None:
                try:
                    bar_open = _extract_bar_open(bars, pd.Timestamp(ref_ts_raw))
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
                order_status=status or "filled",
                order_type=order_type,
                limit_price=limit_price,
            )
            updated += 1
        elif status in TERMINAL_UNFILLED_STATUSES:
            followup_price: float | None = None
            bar_open = row.get("bar_open")
            if bars is not None:
                try:
                    ref_ts = pd.Timestamp(ref_ts_raw)
                    if bar_open is None:
                        bar_open = _extract_bar_open(bars, ref_ts)
                    followup_price = _extract_followup_close(bars, ref_ts)
                except Exception:
                    followup_price = None
            journal.record_unfilled(
                order_id=order_id,
                ts=row["ts"],
                symbol=row["symbol"],
                strategy=row["strategy"],
                side=row["side"],
                order_status=status,
                bar_ts=row.get("bar_ts"),
                signal_price=row.get("signal_price"),
                bar_open=bar_open,
                order_type=order_type,
                limit_price=limit_price,
                followup_price=followup_price,
            )
            updated += 1
    return updated
