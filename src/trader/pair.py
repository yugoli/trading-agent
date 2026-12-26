"""Backtest a signed strategy on a long/inverse ETF pair.

The signal is computed on the long ETF's bars. A target of +w holds w of the long ETF,
-w holds w of the inverse ETF, 0 is cash; never both. Signal at bar close, fill at the
next bar's open, cost charged per side on every change in either leg.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trader.backtest import DEFAULT_CASH, DEFAULT_COST_BPS, BacktestResult
from trader.strategy import StrategySpec, target_positions

TRADING_DAYS = 252


class PairError(ValueError):
    pass


def _open_to_open(bars: pd.DataFrame) -> pd.Series:
    """Return earned holding from this bar's open to the next bar's open (last bar: to its close)."""
    nxt = bars["Open"].shift(-1).fillna(bars["Close"])
    return nxt / bars["Open"] - 1


def _trade_returns(held: pd.Series, bar_returns: pd.Series, round_trip_cost: float) -> pd.Series:
    """Percent return of each trade: a run of bars holding the same side."""
    side = np.sign(held)
    run_id = (side != side.shift()).cumsum()
    holding = side != 0
    if not holding.any():
        return pd.Series(dtype=float)
    grouped = (1 + bar_returns[holding]).groupby(run_id[holding]).prod() - 1
    weights = held.abs()[holding].groupby(run_id[holding]).first()
    return (grouped - round_trip_cost * weights) * 100


def run_pair_backtest(
    spec: StrategySpec,
    long_bars: pd.DataFrame,
    short_bars: pd.DataFrame,
    cash: float = DEFAULT_CASH,
    cost_bps: float = DEFAULT_COST_BPS,
    target: pd.Series | None = None,
) -> BacktestResult:
    if not spec.signed:
        raise PairError(f"{spec.name} is not a signed strategy; use the single-symbol backtest")
    common = long_bars.index.intersection(short_bars.index)
    if len(common) < 2:
        raise PairError("long and inverse bars do not overlap")
    long_bars, short_bars = long_bars.loc[common], short_bars.loc[common]

    target = target_positions(spec, long_bars) if target is None else target.reindex(common).fillna(0.0)
    held = target.shift(1).fillna(0.0)  # decided at bar t's close, held from bar t+1's open
    long_w, short_w = held.clip(lower=0), (-held).clip(lower=0)
    gross = long_w * _open_to_open(long_bars) + short_w * _open_to_open(short_bars)
    cost_rate = cost_bps / 10_000
    turnover = long_w.diff().abs().fillna(long_w) + short_w.diff().abs().fillna(short_w)
    net = gross - turnover * cost_rate

    equity = cash * (1 + net).cumprod()
    daily = equity.resample("1D").last().dropna().pct_change().dropna()
    drawdown = equity / equity.cummax() - 1
    trades = _trade_returns(held, long_w * _open_to_open(long_bars) + short_w * _open_to_open(short_bars), 2 * cost_rate)
    wins, losses = trades[trades > 0], -trades[trades < 0]
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    sharpe = float(daily.mean() / daily.std() * np.sqrt(TRADING_DAYS)) if len(daily) > 1 and daily.std() > 0 else 0.0

    return BacktestResult(
        strategy=spec.name,
        start=common[0],
        end=common[-1],
        bars=len(common),
        return_pct=float(equity.iloc[-1] / cash - 1) * 100,
        buy_hold_pct=float(long_bars["Close"].iloc[-1] / long_bars["Open"].iloc[0] - 1) * 100,
        sharpe=sharpe,
        max_drawdown_pct=float(drawdown.min()) * 100,
        trades=len(trades),
        win_rate_pct=float(len(wins) / len(trades) * 100) if len(trades) else 0.0,
        exposure_pct=float((held != 0).mean()) * 100,
        avg_win_pct=avg_win,
        avg_loss_pct=avg_loss,
        payoff_ratio=avg_win / avg_loss if avg_loss > 0 else 0.0,
        worst_trade_pct=float(losses.max()) if len(losses) else 0.0,
        expectancy_pct=float(trades.mean()) if len(trades) else 0.0,
        profit_factor=float(wins.sum() / losses.sum()) if losses.sum() > 0 else 0.0,
        worst_day_pct=float(daily.min() * 100) if len(daily) else 0.0,
        daily_returns=daily,
        trade_returns=tuple(float(x) / 100.0 for x in trades),
    )


def walk_forward_pair(
    spec: StrategySpec, long_bars: pd.DataFrame, short_bars: pd.DataFrame, split: float = 0.7, **kwargs: float
) -> tuple[BacktestResult, BacktestResult]:
    if not 0 < split < 1:
        raise ValueError(f"split must be between 0 and 1, got {split}")
    common = long_bars.index.intersection(short_bars.index)
    cut = common[int(len(common) * split)]
    first = run_pair_backtest(spec, long_bars[long_bars.index < cut], short_bars[short_bars.index < cut], **kwargs)
    second = run_pair_backtest(spec, long_bars[long_bars.index >= cut], short_bars[short_bars.index >= cut], **kwargs)
    return first, second
