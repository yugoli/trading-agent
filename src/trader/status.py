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


def _summary_line(rows: tuple[DeploymentStatus, ...], account: AccountStatus) -> str:
    if not rows:
        return "Summary: No strategies deployed."
    total_buys = sum(r.buys for r in rows)
    total_sells = sum(r.sells for r in rows)
    total_blocked = sum(r.blocked for r in rows)
    active = [f"{r.strategy} on {r.symbol} (${r.position_usd:,.2f})" for r in rows if r.position_usd >= 1.0]
    trades_text = (
        f"{total_buys} buy{'s' if total_buys != 1 else ''}, {total_sells} sell{'s' if total_sells != 1 else ''}"
        if (total_buys or total_sells)
        else "quiet session (no trades triggered)"
    )
    pos_text = f"open: {', '.join(active)}" if active else "all flat (100% cash)"
    blocked_text = f", {total_blocked} blocked" if total_blocked else ""
    return f"Summary: {trades_text}{blocked_text}; {pos_text}; day P&L ${account.day_pnl_usd:+.2f}."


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
    lines = [
        f"# {TITLES[kind]} — {when}",
        "",
        _summary_line(rows, account),
        f"Paper account equity ${account.equity_usd:,.2f} | day P&L ${account.day_pnl_usd:+.2f} | "
        f"drawdown from peak ${account.drawdown_usd:.2f}",
        "Risk: " + ("; ".join(alerts) if alerts else "OK, no limits hit"),
    ]
    if regime_line:
        lines.append(regime_line)
    if slippage_line:
        lines.append(slippage_line)
    lines.append("")
    if not rows:
        return "\n".join([*lines, "No strategies deployed."])
    lines += [
        "| Strategy | Symbol | Size | Position $ | Day P&L $ | Buys | Sells | Blocked | Bars seen | Feed gaps |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r.strategy} | {r.symbol} | {r.size:.0%} | {r.position_usd:,.2f} | {r.day_pnl_usd:+.2f} | "
        f"{r.buys} | {r.sells} | {r.blocked} | {r.evaluations} | {r.gaps} ({r.unfilled_minutes} unfilled) |"
        for r in rows
    ]
    silent = [r.symbol for r in rows if r.evaluations == 0]
    if silent:
        lines += ["", f"No bars evaluated today for: {', '.join(silent)}. Runner may be down or the market closed."]
    holes = [f"{r.symbol} ({r.unfilled_minutes} min)" for r in rows if r.unfilled_minutes > 0]
    if holes:
        lines += ["", f"Data gaps not backfilled for: {', '.join(holes)}. Signals on those bars may be off."]
    return "\n".join(lines)
