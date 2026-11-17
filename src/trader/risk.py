"""Deterministic risk gate. Every order passes through `check` before reaching the broker.

Pure functions, no I/O. Exits are always allowed so the gate can never trap a position.
"""

from __future__ import annotations

from dataclasses import dataclass

DUST_USD = 1.0  # positions smaller than this count as flat


@dataclass(frozen=True)
class RiskLimits:
    max_position_usd: float
    max_daily_loss_usd: float
    max_orders_per_day: int
    max_bar_age_s: float
    max_drawdown_usd: float = float("inf")  # fall from peak equity that invalidates the strategy

    def __post_init__(self) -> None:
        for field, value in vars(self).items():
            if value <= 0:
                raise ValueError(f"{field} must be positive, got {value}")


@dataclass(frozen=True)
class RiskState:
    day_pnl_usd: float
    orders_today: int
    position_usd: float
    kill_switch: bool
    drawdown_usd: float = 0.0  # peak equity since deployment minus current equity


@dataclass(frozen=True)
class OrderIntent:
    symbol: str
    side: str  # "buy" | "sell"
    notional_usd: float
    bar_age_s: float  # seconds since the bar that produced the signal closed


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


def check(intent: OrderIntent, state: RiskState, limits: RiskLimits) -> Decision:
    if intent.side not in ("buy", "sell"):
        return Decision(False, f"invalid side {intent.side!r}")
    if intent.notional_usd <= 0:
        return Decision(False, f"invalid notional {intent.notional_usd}")
    if intent.side == "sell":
        return Decision(True, "exit always allowed")
    if state.kill_switch:
        return Decision(False, "kill switch engaged")
    if state.day_pnl_usd <= -limits.max_daily_loss_usd:
        return Decision(False, f"daily loss limit hit ({state.day_pnl_usd:.2f})")
    if state.drawdown_usd >= limits.max_drawdown_usd:
        return Decision(False, f"drawdown limit hit ({state.drawdown_usd:.2f} from peak): strategy invalidated")
    if state.orders_today >= limits.max_orders_per_day:
        return Decision(False, f"order count limit hit ({state.orders_today})")
    if state.position_usd + intent.notional_usd > limits.max_position_usd:
        return Decision(False, "position size limit exceeded")
    if intent.bar_age_s > limits.max_bar_age_s:
        return Decision(False, f"stale data ({intent.bar_age_s:.0f}s old)")
    return Decision(True, "ok")


def plan_order(
    symbol: str,
    target_frac: float,
    position_usd: float,
    equity_usd: float,
    limits: RiskLimits,
    bar_age_s: float,
) -> OrderIntent | None:
    """Turn a target fraction into at most one order. Enters and exits only; no rebalancing."""
    holding = position_usd >= DUST_USD
    if target_frac > 0 and not holding:
        # target is a fraction of allowed capital, which is the position cap or equity if smaller
        notional = round(target_frac * min(equity_usd, limits.max_position_usd), 2)
        return OrderIntent(symbol, "buy", notional, bar_age_s) if notional >= DUST_USD else None
    if target_frac == 0 and holding:
        return OrderIntent(symbol, "sell", round(position_usd, 2), bar_age_s)
    return None
