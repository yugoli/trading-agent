"""Midday and end-of-day report rendering. Pure: live.py gathers the numbers."""

from __future__ import annotations

from dataclasses import dataclass

from trader.risk import RiskLimits

TITLES = {"midday": "Midday report", "eod": "EOD report"}


@dataclass(frozen=True)
class Fill:
    side: str  # "buy" | "sell"
    qty: float
    price: float


@dataclass(frozen=True)
class AccountStatus:
    equity_usd: float
    day_pnl_usd: float
    drawdown_usd: float
    kill_switch: bool


@dataclass(frozen=True)
class DeploymentStatus:
    strategy: str
    symbol: str
    size: float
    position_usd: float
    day_pnl_usd: float
    buys: int
    sells: int
    blocked: int  # orders the risk gate refused today
    evaluations: int  # bars the strategy was evaluated on today
    gaps: int = 0  # holes the live stream left today
    unfilled_minutes: int = 0  # minutes in those holes the REST backfill could not recover
    qty: float = 0.0
    entry_price: float = 0.0
    current_price: float = 0.0
    open_pnl_usd: float = 0.0
    open_pnl_pct: float = 0.0
    trigger_state: str = ""  # e.g. "LIVE", "Watching", "Idle today", "Paused (trend)", "Done for day"
    trigger_detail: str = ""  # exact price/indicator/date level needed to enter or exit
    fills: tuple[Fill, ...] = ()


def day_pnl(fills: tuple[Fill, ...], position_qty: float, last_price: float, prior_close: float) -> float:
    """Today's profit on one symbol: cash from trades plus the open position marked to market,
    less what any position carried in from yesterday was worth at the prior close."""
    bought = sum(f.qty for f in fills if f.side == "buy")
    sold = sum(f.qty for f in fills if f.side == "sell")
    cash = sum(f.qty * f.price * (1 if f.side == "sell" else -1) for f in fills)
    carried_qty = position_qty - (bought - sold)
    return cash + position_qty * last_price - carried_qty * prior_close


def _alerts(account: AccountStatus, limits: RiskLimits) -> list[str]:
    alerts = []
    if account.kill_switch:
        alerts.append("KILL file present: new entries blocked")
    if account.day_pnl_usd <= -limits.max_daily_loss_usd:
        alerts.append(f"daily loss limit hit ({account.day_pnl_usd:+.2f} vs -{limits.max_daily_loss_usd:.0f})")
    if account.drawdown_usd >= limits.max_drawdown_usd:
        alerts.append(f"drawdown limit hit ({account.drawdown_usd:.2f} vs {limits.max_drawdown_usd:.0f}): strategies invalidated")
    return alerts


def _is_live(row: DeploymentStatus) -> bool:
    return abs(row.position_usd) >= 1.0


def _fmt_price(val: float) -> str:
    return f"${val:,.2f}" if val > 0 else "—"


def _fmt_qty(val: float) -> str:
    if val == 0:
        return "—"
    return f"{val:g}" if abs(val - round(val)) < 1e-6 else f"{val:.4f}"


def _fmt_open_pnl(row: DeploymentStatus) -> str:
    if row.entry_price > 0 or row.open_pnl_usd != 0.0:
        return f"${row.open_pnl_usd:+,.2f} ({row.open_pnl_pct:+.1f}%)"
    return "—"


def _fmt_fills(fills: tuple[Fill, ...]) -> str:
    if not fills:
        return "—"
    return ", ".join(f"{f.side.upper()} {_fmt_qty(f.qty)} @ ${f.price:,.2f}" for f in fills)


def _summary_line(rows: tuple[DeploymentStatus, ...], account: AccountStatus) -> str:
    if not rows:
        return "Summary: No strategies deployed."
    live = [r for r in rows if _is_live(r)]
    flat = [r for r in rows if not _is_live(r)]
    total_buys = sum(r.buys for r in rows)
    total_sells = sum(r.sells for r in rows)
    total_blocked = sum(r.blocked for r in rows)
    open_pnl = sum(r.open_pnl_usd for r in live)

    if live:
        names = ", ".join(f"{r.symbol} (${r.position_usd:,.0f})" for r in live)
        live_text = f"{len(live)} live ({names}, open P&L ${open_pnl:+,.2f})"
    else:
        live_text = "0 live (100% cash)"
    flat_text = f"{len(flat)} flat/watching"
    trades_text = (
        f"{total_buys} buy{'s' if total_buys != 1 else ''}, {total_sells} sell{'s' if total_sells != 1 else ''} today"
        if (total_buys or total_sells)
        else "no trades executed today"
    )
    blocked_text = f", {total_blocked} blocked" if total_blocked else ""
    return f"Summary: {live_text}; {flat_text}; {trades_text}{blocked_text}; day P&L ${account.day_pnl_usd:+,.2f}."


def render_report(
    kind: str,
    when: str,
    account: AccountStatus,
    limits: RiskLimits,
    rows: tuple[DeploymentStatus, ...],
    *,
    slippage_line: str = "",
    regime_line: str = "",
) -> str:
    alerts = _alerts(account, limits)
    live = [r for r in rows if _is_live(r)]
    flat = [r for r in rows if not _is_live(r)]
    traded = [r for r in rows if r.buys or r.sells or r.blocked]
    open_pnl_total = sum(r.open_pnl_usd for r in live)
    prior_equity = account.equity_usd - account.day_pnl_usd
    day_pct = (account.day_pnl_usd / prior_equity * 100.0) if prior_equity > 0 else 0.0

    lines = [
        f"# {TITLES[kind]} — {when}",
        "",
        _summary_line(rows, account),
        f"Paper account equity ${account.equity_usd:,.2f} | day P&L ${account.day_pnl_usd:+,.2f} ({day_pct:+.2f}%) | "
        f"open unrealized P&L ${open_pnl_total:+,.2f} | drawdown from peak ${account.drawdown_usd:.2f}",
        "Risk: " + ("; ".join(alerts) if alerts else "OK, no limits hit"),
    ]
    if regime_line:
        lines.append(regime_line)
    if slippage_line:
        lines.append(slippage_line)
    lines.append("")

    if not rows:
        return "\n".join([*lines, "No strategies deployed."])

    # 1. Live Open Positions
    lines.append("## 1. Live Open Positions")
    if live:
        lines += [
            "| Strategy | Symbol | Shares | Entry $ | Current $ | Value $ | Open P&L | Day P&L $ | Exit Rule / Target |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in live:
            lines.append(
                f"| {r.strategy} | {r.symbol} | {_fmt_qty(r.qty)} | {_fmt_price(r.entry_price)} | "
                f"{_fmt_price(r.current_price)} | ${r.position_usd:,.2f} | {_fmt_open_pnl(r)} | "
                f"{r.day_pnl_usd:+.2f} | {r.trigger_detail or 'holding until exit signal'} |"
            )
    else:
        lines.append("None — 100% cash right now.")
    lines.append("")

    # 2. Trades Executed Today
    lines.append("## 2. Trades Executed Today")
    if traded:
        lines += [
            "| Strategy | Symbol | Buys | Sells | Blocked | Day P&L $ | Fills |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in traded:
            lines.append(
                f"| {r.strategy} | {r.symbol} | {r.buys} | {r.sells} | {r.blocked} | "
                f"{r.day_pnl_usd:+.2f} | {_fmt_fills(r.fills)} |"
            )
    else:
        lines.append("No trades executed or blocked today.")
    lines.append("")

    # 3. Watching — Flat / Waiting For Entry Level
    lines.append("## 3. Watching — Not In Trade (Waiting For Entry Level)")
    if flat:
        lines += [
            "| Strategy | Symbol | Status | Last $ | Trigger / Level Needed To Enter | Size |",
            "|---|---|---|---|---|---|",
        ]
        for r in flat:
            state = r.trigger_state or ("Blocked" if r.blocked else "Watching")
            detail = r.trigger_detail or "waiting for entry signal"
            lines.append(
                f"| {r.strategy} | {r.symbol} | {state} | {_fmt_price(r.current_price)} | {detail} | {r.size:.0%} |"
            )
    else:
        lines.append("All deployed strategies are currently in a trade.")

    # 4. System Health (compact unless gaps/silent symbols exist)
    silent = [r.symbol for r in rows if r.evaluations == 0]
    gapped = [r for r in rows if r.gaps > 0 or r.unfilled_minutes > 0]
    if gapped:
        lines += [
            "",
            "## 4. Feed Health",
            "| Strategy | Symbol | Bars seen | Feed gaps |",
            "|---|---|---|---|",
        ]
        for r in gapped:
            lines.append(f"| {r.strategy} | {r.symbol} | {r.evaluations} | {r.gaps} ({r.unfilled_minutes} unfilled) |")
    if silent:
        lines += ["", f"No bars evaluated today for: {', '.join(silent)}. Runner may be down or the market closed."]
    holes = [f"{r.symbol} ({r.unfilled_minutes} min)" for r in rows if r.unfilled_minutes > 0]
    if holes:
        lines += ["", f"Data gaps not backfilled for: {', '.join(holes)}. Signals on those bars may be off."]
    return "\n".join(lines)
