"""Forward-vs-backtest scoreboard, retired-sleeve tracking, and replay-vs-live parity.

Unifies:
  - Honest sleeve accounting: includes BOTH live deployments and retired/removed sleeves from journal.db.
  - Execution quality: realized fill slippage + unfilled limit-order fill rate and adverse selection.
  - Statistical calibration: session-clustered forward t-stat, backtest stretch percentile, and years to t=2.
  - Replay parity: diffs causal backtest signal transitions on the paper window against live submitted orders.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from trader.backtest import DEFAULT_COST_BPS, run_backtest
from trader.bars import timeframe_delta
from trader.deploy import Deployment
from trader.journal import Journal
from trader.slippage import (
    FillRateSummary,
    SlippageRecord,
    summarize as summarize_slippage,
    summarize_fill_rate,
)
from trader.strategy import REGISTRY, StrategySpec, target_positions
from trader.verifier import (
    daily_clustered_t,
    forward_stretch_percentile,
    years_to_significance,
)


@dataclass(frozen=True)
class ForwardTrade:
    entry_ts: str
    exit_ts: str
    entry_date: str
    entry_price: float
    exit_price: float
    qty: float
    return_pct: float
    pnl_usd: float


@dataclass(frozen=True)
class ParityResult:
    replay_signals: int
    live_orders: int
    matched: int
    parity_pct: float


@dataclass(frozen=True)
class SleeveForwardReport:
    strategy: str
    symbol: str
    status: str  # "LIVE" | "RETIRED" | "CATALYST"
    trades: int
    open_qty: float
    win_rate_pct: float
    mean_return_pct: float
    total_return_pct: float
    total_pnl_usd: float
    profit_factor: float
    daily_t: float | None
    distinct_days: int
    fill_rate: FillRateSummary | None
    mean_slip_bps: float | None
    bt_stretch_pct: float | None
    years_to_t2: float | None
    parity: ParityResult | None
    bt_gap_filtered: int
    flags: tuple[str, ...]


@dataclass(frozen=True)
class RollupSummary:
    label: str
    sleeves: int
    trades: int
    total_pnl_usd: float
    mean_return_pct: float
    win_rate_pct: float
    profit_factor: float


@dataclass(frozen=True)
class ForwardAudit:
    sleeves: tuple[SleeveForwardReport, ...]
    live_rollup: RollupSummary
    retired_rollup: RollupSummary
    combined_rollup: RollupSummary


def reconstruct_round_trips(records: Sequence[SlippageRecord]) -> tuple[tuple[ForwardTrade, ...], float]:
    """Pair chronological buy/sell fills for one sleeve into closed round-trip trades + remaining open qty."""
    filled = sorted(
        (r for r in records if r.fill_price is not None and r.filled_qty is not None and r.filled_qty > 0),
        key=lambda r: r.fill_ts or r.ts,
    )
    open_qty = 0.0
    avg_entry = 0.0
    entry_ts = ""
    trades: list[ForwardTrade] = []

    for r in filled:
        px = float(r.fill_price)  # type: ignore[arg-type]
        qty = float(r.filled_qty)  # type: ignore[arg-type]
        when = r.fill_ts or r.ts
        side = r.side.lower()
        if side == "buy":
            if open_qty <= 1e-9:
                open_qty = qty
                avg_entry = px
                entry_ts = when
            else:
                total = open_qty + qty
                avg_entry = (avg_entry * open_qty + px * qty) / total
                open_qty = total
        elif side == "sell" and open_qty > 1e-9:
            closed = min(open_qty, qty)
            ret_pct = (px / avg_entry - 1.0) * 100.0 if avg_entry > 0 else 0.0
            pnl_usd = (px - avg_entry) * closed
            entry_date = entry_ts[:10] if len(entry_ts) >= 10 else when[:10]
            trades.append(
                ForwardTrade(
                    entry_ts=entry_ts,
                    exit_ts=when,
                    entry_date=entry_date,
                    entry_price=round(avg_entry, 4),
                    exit_price=round(px, 4),
                    qty=round(closed, 6),
                    return_pct=round(ret_pct, 4),
                    pnl_usd=round(pnl_usd, 2),
                )
            )
            open_qty = max(0.0, open_qty - closed)
            if open_qty <= 1e-9:
                open_qty = 0.0
                avg_entry = 0.0
                entry_ts = ""
    return tuple(trades), round(open_qty, 6)


def _to_utc(ts: object) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


def replay_signal_parity(
    spec: StrategySpec,
    bars: pd.DataFrame,
    live_orders: Sequence[tuple[str, str]],
    *,
    window_start: pd.Timestamp | None = None,
    window_end: pd.Timestamp | None = None,
    tolerance_bars: int = 1,
) -> ParityResult:
    """Compare causal backtest signal transitions on the paper window against live submitted orders."""
    target = target_positions(spec, bars)
    idx_utc = pd.DatetimeIndex([_to_utc(ts) for ts in target.index])

    live_parsed: list[tuple[pd.Timestamp, str]] = []
    for raw_ts, side in live_orders:
        try:
            live_parsed.append((_to_utc(raw_ts), side.lower()))
        except Exception:
            continue

    if not live_parsed and (window_start is None or window_end is None):
        return ParityResult(replay_signals=0, live_orders=0, matched=0, parity_pct=100.0)

    delta = timeframe_delta(spec.timeframe)
    tol = max(delta * (tolerance_bars + 1), pd.Timedelta(minutes=15))
    if spec.timeframe == "1d":
        tol = pd.Timedelta(days=2)

    w_start = _to_utc(window_start) if window_start is not None else min(t for t, _ in live_parsed) - tol
    w_end = _to_utc(window_end) if window_end is not None else max(t for t, _ in live_parsed) + tol

    vals = target.to_numpy(dtype=float)
    replay_events: list[tuple[pd.Timestamp, str]] = []
    for i in range(len(vals)):
        prev = vals[i - 1] if i > 0 else 0.0
        cur = vals[i]
        if prev <= 0.0 and cur > 0.0:
            side = "buy"
        elif prev > 0.0 and cur <= 0.0:
            side = "sell"
        else:
            continue
        ts = idx_utc[i]
        if w_start <= ts <= w_end:
            replay_events.append((ts, side))

    used_live: set[int] = set()
    matched = 0
    for r_ts, r_side in replay_events:
        best_j: int | None = None
        best_diff: pd.Timedelta | None = None
        for j, (l_ts, l_side) in enumerate(live_parsed):
            if j in used_live or l_side != r_side:
                continue
            diff = abs(l_ts - r_ts)
            if diff <= tol and (best_diff is None or diff < best_diff):
                best_diff = diff
                best_j = j
        if best_j is not None:
            used_live.add(best_j)
            matched += 1

    denom = max(len(replay_events), len(live_parsed))
    parity = (matched / denom * 100.0) if denom > 0 else 100.0
    return ParityResult(
        replay_signals=len(replay_events),
        live_orders=len(live_parsed),
        matched=matched,
        parity_pct=round(parity, 1),
    )


def _rollup(label: str, rows: Sequence[SleeveForwardReport], all_trades: Sequence[ForwardTrade]) -> RollupSummary:
    n = len(all_trades)
    if n == 0:
        return RollupSummary(label, len(rows), 0, 0.0, 0.0, 0.0, 0.0)
    rets = [t.return_pct for t in all_trades]
    pnls = [t.pnl_usd for t in all_trades]
    wins = [p for p in pnls if p > 0]
    losses = [-p for p in pnls if p < 0]
    pf = (sum(wins) / sum(losses)) if losses else (float("inf") if wins else 0.0)
    return RollupSummary(
        label=label,
        sleeves=len(rows),
        trades=n,
        total_pnl_usd=round(sum(pnls), 2),
        mean_return_pct=round(float(np.mean(rets)), 3),
        win_rate_pct=round(sum(1 for r in rets if r > 0) / n * 100.0, 1),
        profit_factor=round(pf, 2) if math.isfinite(pf) else pf,
    )


def audit_forward(
    journal: Journal,
    deployments: Sequence[Deployment],
    *,
    bar_loader: Callable[[str, str, str], pd.DataFrame | None] | None = None,
    cost_bps: float = DEFAULT_COST_BPS,
    include_catalysts: bool = False,
) -> ForwardAudit:
    """Build an honest forward scoreboard covering both LIVE and RETIRED sleeves."""
    live_keys = {(d.strategy, d.symbol.upper()) for d in deployments}
    journal_keys = set(journal.all_sleeve_keys())
    all_keys = sorted(live_keys | journal_keys)

    reports: list[SleeveForwardReport] = []
    live_trades: list[ForwardTrade] = []
    retired_trades: list[ForwardTrade] = []
    combined_trades: list[ForwardTrade] = []

    for strategy, symbol in all_keys:
        is_catalyst = strategy.startswith("catalyst:")
        if is_catalyst and not include_catalysts:
            continue
        status = "CATALYST" if is_catalyst else ("LIVE" if (strategy, symbol) in live_keys else "RETIRED")
        recs = journal.slippage_records(symbol=symbol, strategy=strategy)
        trades, open_qty = reconstruct_round_trips(recs)
        fr = summarize_fill_rate(recs)

        slip_vals = [
            r.slip_vs_open_bps if r.slip_vs_open_bps is not None else r.slip_vs_signal_bps
            for r in recs
            if r.fill_price is not None
        ]
        slip_clean = [float(v) for v in slip_vals if v is not None]
        slip_sum = summarize_slippage(slip_clean, assumed_bps=cost_bps) if slip_clean else None

        n_tr = len(trades)
        if n_tr > 0:
            rets_pct = [t.return_pct for t in trades]
            rets_dec = [t.return_pct / 100.0 for t in trades]
            dates = [t.entry_date for t in trades]
            win_rate = sum(1 for r in rets_pct if r > 0) / n_tr * 100.0
            mean_ret = float(np.mean(rets_pct))
            total_ret = float(np.prod(1.0 + np.clip(np.asarray(rets_dec), -0.999, None)) - 1.0) * 100.0
            total_pnl = sum(t.pnl_usd for t in trades)
            wins_usd = sum(t.pnl_usd for t in trades if t.pnl_usd > 0)
            loss_usd = sum(-t.pnl_usd for t in trades if t.pnl_usd < 0)
            pf = (wins_usd / loss_usd) if loss_usd > 0 else (float("inf") if wins_usd > 0 else 0.0)
            dt_stat, dist_days = daily_clustered_t(rets_dec, dates)
        else:
            rets_dec = []
            win_rate = 0.0
            mean_ret = 0.0
            total_ret = 0.0
            total_pnl = 0.0
            pf = 0.0
            dt_stat, dist_days = None, 0

        bt_stretch: float | None = None
        yrs_t2: float | None = None
        parity: ParityResult | None = None
        bt_gap_filtered = 0

        if bar_loader is not None and strategy in REGISTRY:
            spec = REGISTRY[strategy]
            if not spec.signed:
                try:
                    bars = bar_loader(symbol, spec.timeframe, spec.session)
                except Exception:
                    bars = None
                if bars is not None and not bars.empty:
                    bt = run_backtest(spec, bars, cost_bps=cost_bps)
                    bt_gap_filtered = bt.gap_filtered_trades
                    yrs_t2 = years_to_significance(bt.daily_returns, target_t=2.0)
                    if rets_dec and bt.trade_returns:
                        bt_stretch = forward_stretch_percentile(bt.trade_returns, rets_dec)
                    live_orders = journal.order_events(strategy, symbol)
                    if live_orders:
                        parity = replay_signal_parity(spec, bars, live_orders)

        flags: list[str] = []
        if bt_stretch is not None and bt_stretch < 5.0 and n_tr >= 5:
            flags.append(f"STRETCH<{bt_stretch:.0f}%")
        if parity is not None and parity.replay_signals + parity.live_orders >= 4 and parity.parity_pct < 80.0:
            flags.append(f"PARITY={parity.parity_pct:.0f}%")
        if fr is not None and fr.adverse_selection_flag:
            flags.append(f"ADVERSE_LIM(+{fr.mean_missed_bps:.0f}bp)")
        if slip_sum is not None and slip_sum.exceeds_assumed:
            flags.append(f"SLIP>{cost_bps:g}bp")
        if bt_gap_filtered > 0:
            flags.append(f"GAP_FILT={bt_gap_filtered}")

        row = SleeveForwardReport(
            strategy=strategy,
            symbol=symbol,
            status=status,
            trades=n_tr,
            open_qty=open_qty,
            win_rate_pct=round(win_rate, 1),
            mean_return_pct=round(mean_ret, 3),
            total_return_pct=round(total_ret, 2),
            total_pnl_usd=round(total_pnl, 2),
            profit_factor=round(pf, 2) if math.isfinite(pf) else pf,
            daily_t=dt_stat,
            distinct_days=dist_days,
            fill_rate=fr,
            mean_slip_bps=slip_sum.mean_bps if slip_sum is not None else None,
            bt_stretch_pct=bt_stretch,
            years_to_t2=yrs_t2,
            parity=parity,
            bt_gap_filtered=bt_gap_filtered,
            flags=tuple(flags),
        )
        reports.append(row)
        combined_trades.extend(trades)
        if status == "LIVE":
            live_trades.extend(trades)
        elif status == "RETIRED":
            retired_trades.extend(trades)

    live_rows = [r for r in reports if r.status == "LIVE"]
    retired_rows = [r for r in reports if r.status == "RETIRED"]
    return ForwardAudit(
        sleeves=tuple(reports),
        live_rollup=_rollup("LIVE", live_rows, live_trades),
        retired_rollup=_rollup("RETIRED", retired_rows, retired_trades),
        combined_rollup=_rollup("COMBINED (live+retired)", reports, combined_trades),
    )


def _fmt_opt(val: float | None, fmt: str) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "-"
    return fmt.format(val)


def render_forward_audit(audit: ForwardAudit) -> str:
    if not audit.sleeves:
        return "No live or historical paper sleeves found in deployments.json or journal.db."
    lines = [
        "Forward Paper Scoreboard (LIVE + RETIRED sleeves; no survivorship omission)",
        "",
        f"{'State':<8} {'Sleeve':<24} {'Tr':>3} {'Win%':>5} {'Mean%':>7} {'P&L$':>9} {'PF':>5} "
        f"{'t':>6} {'Fill%':>6} {'MissBp':>7} {'BtPct':>6} {'YrsT2':>6} {'Parity':>7}  Flags",
    ]
    for s in audit.sleeves:
        sleeve = f"{s.strategy}/{s.symbol}"
        pf_str = "inf" if math.isinf(s.profit_factor) else (f"{s.profit_factor:.2f}" if s.trades else "-")
        fill_str = f"{s.fill_rate.fill_rate_pct:.0f}%" if (s.fill_rate and (s.fill_rate.filled + s.fill_rate.unfilled_terminal) > 0) else "-"
        miss_str = _fmt_opt(s.fill_rate.mean_missed_bps if s.fill_rate else None, "{:+.1f}")
        bt_str = _fmt_opt(s.bt_stretch_pct, "{:.0f}%")
        yrs_str = _fmt_opt(s.years_to_t2, "{:.1f}y")
        par_str = f"{s.parity.matched}/{s.parity.replay_signals}" if s.parity is not None else "-"
        lines.append(
            f"{s.status:<8} {sleeve:<24} {s.trades:>3} "
            f"{(f'{s.win_rate_pct:.0f}%' if s.trades else '-'):>5} "
            f"{(f'{s.mean_return_pct:+.2f}%' if s.trades else '-'):>7} "
            f"{s.total_pnl_usd:>+9.2f} {pf_str:>5} "
            f"{_fmt_opt(s.daily_t, '{:+.2f}'):>6} {fill_str:>6} {miss_str:>7} "
            f"{bt_str:>6} {yrs_str:>6} {par_str:>7}  {', '.join(s.flags) or 'ok'}"
        )

    lines.append("")
    lines.append("Rollups (retired sleeves included in combined total):")
    for r in (audit.live_rollup, audit.retired_rollup, audit.combined_rollup):
        pf_str = "inf" if math.isinf(r.profit_factor) else f"{r.profit_factor:.2f}"
        lines.append(
            f"  {r.label:<24} sleeves={r.sleeves:<2} trades={r.trades:<4} "
            f"win={r.win_rate_pct:4.1f}% mean={r.mean_return_pct:+.2f}% "
            f"P&L=${r.total_pnl_usd:+,.2f} PF={pf_str}"
        )
    return "\n".join(lines)


def forward_audit_to_dict(audit: ForwardAudit) -> dict[str, Any]:
    return asdict(audit)
