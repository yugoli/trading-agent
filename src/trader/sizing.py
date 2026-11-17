"""Position sizing from backtest evidence.

Two limits, take the smaller:
  - half-Kelly: bet in proportion to measured edge, halved because the odds are estimates
  - risk-based: size so the worst observed trade costs a fixed fraction of equity

No measured edge means size zero.
"""

from __future__ import annotations

from trader.backtest import BacktestResult

DEFAULT_RISK_PER_TRADE = 0.01  # fraction of equity lost if the worst observed trade repeats
DEFAULT_CAP = 1.0  # cash account: never more than 100% of allowed capital


def half_kelly(win_rate: float, payoff: float) -> float:
    """Half of the Kelly stake (fraction of equity put at risk). Zero when the edge is not positive."""
    if payoff <= 0:
        return 0.0
    return max(0.0, (win_rate - (1 - win_rate) / payoff) / 2)


def risk_based_fraction(risk_per_trade: float, loss_at_stop_pct: float) -> float:
    """Position fraction such that a loss of `loss_at_stop_pct` costs `risk_per_trade` of equity."""
    if loss_at_stop_pct <= 0:
        return 0.0
    return risk_per_trade / (loss_at_stop_pct / 100)


def position_fraction(
    result: BacktestResult, risk_per_trade: float = DEFAULT_RISK_PER_TRADE, cap: float = DEFAULT_CAP
) -> float:
    """Fraction of allowed capital to deploy per trade, in [0, cap]."""
    if not 0 < risk_per_trade <= 1:
        raise ValueError(f"risk_per_trade must be in (0, 1], got {risk_per_trade}")
    stake = half_kelly(result.win_rate_pct / 100, result.payoff_ratio)
    if stake == 0.0:
        return 0.0
    kelly_position = stake / (result.avg_loss_pct / 100) if result.avg_loss_pct > 0 else cap
    return min(kelly_position, risk_based_fraction(risk_per_trade, result.worst_trade_pct), cap)
