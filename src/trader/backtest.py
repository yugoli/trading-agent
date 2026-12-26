"""Backtest a StrategySpec with backtesting.py. Signal at bar close, fill at next bar open."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from backtesting import Backtest, Strategy

from trader.strategy import StrategySpec, target_positions

DEFAULT_CASH = 10_000.0
DEFAULT_COST_BPS = 5.0  # per side; stands in for spread + slippage
POSITION_FRACTION_CAP = 0.99  # leave room for costs


@dataclass(frozen=True)
class BacktestResult:
    strategy: str
    start: pd.Timestamp
    end: pd.Timestamp
    bars: int
    return_pct: float
    buy_hold_pct: float
    sharpe: float
    max_drawdown_pct: float
    trades: int
    win_rate_pct: float
    exposure_pct: float
    avg_win_pct: float  # mean gain of winning trades, % of position
    avg_loss_pct: float  # mean loss of losing trades, % of position, positive number
    payoff_ratio: float  # avg win / avg loss
    worst_trade_pct: float  # largest single-trade loss, positive number
    expectancy_pct: float  # mean return per trade
    profit_factor: float  # gross profit / gross loss
    worst_day_pct: float  # worst single-day equity change
    daily_returns: pd.Series = field(compare=False, repr=False)
    trade_returns: tuple[float, ...] = field(default=(), compare=False, repr=False)


class _FollowTarget(Strategy):
    target = None  # numpy array aligned to the data, injected per run

    def init(self) -> None:
        self.signal = self.I(lambda: self.target, name="target", plot=False)

    def next(self) -> None:
        want = self.signal[-1]
        if want > 0 and not self.position:
            self.buy(size=min(float(want), POSITION_FRACTION_CAP))
        elif want == 0 and self.position:
            self.position.close()


def _number(value: object) -> float:
    number = float(value)  # type: ignore[arg-type]
    return 0.0 if pd.isna(number) else number


def run_backtest(
    spec: StrategySpec,
    bars: pd.DataFrame,
    cash: float = DEFAULT_CASH,
    cost_bps: float = DEFAULT_COST_BPS,
    target: pd.Series | None = None,
) -> BacktestResult:
    target = target_positions(spec, bars) if target is None else target.reindex(bars.index)
    data = bars.tz_localize(None)  # backtesting.py wants naive timestamps; keep market wall time
    engine = Backtest(
        data,
        _FollowTarget,
        cash=cash,
        commission=cost_bps / 10_000,
        exclusive_orders=True,
        finalize_trades=True,
    )
    stats = engine.run(target=target.to_numpy())
    trade_returns = stats["_trades"]["ReturnPct"] * 100
    wins, losses = trade_returns[trade_returns > 0], -trade_returns[trade_returns < 0]
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    daily = stats["_equity_curve"]["Equity"].resample("1D").last().dropna().pct_change().dropna()
    return BacktestResult(
        strategy=spec.name,
        start=bars.index[0],
        end=bars.index[-1],
        bars=len(bars),
        return_pct=_number(stats["Return [%]"]),
        buy_hold_pct=_number(stats["Buy & Hold Return [%]"]),
        sharpe=_number(stats["Sharpe Ratio"]),
        max_drawdown_pct=_number(stats["Max. Drawdown [%]"]),
        trades=int(stats["# Trades"]),
        win_rate_pct=_number(stats["Win Rate [%]"]),
        exposure_pct=_number(stats["Exposure Time [%]"]),
        avg_win_pct=avg_win,
        avg_loss_pct=avg_loss,
        payoff_ratio=avg_win / avg_loss if avg_loss > 0 else 0.0,
        worst_trade_pct=float(losses.max()) if len(losses) else 0.0,
        expectancy_pct=float(trade_returns.mean()) if len(trade_returns) else 0.0,
        profit_factor=_number(stats["Profit Factor"]),
        worst_day_pct=float(daily.min() * 100) if len(daily) else 0.0,
        daily_returns=daily,
        trade_returns=tuple(float(x) for x in stats["_trades"]["ReturnPct"]),
    )


def walk_forward(
    spec: StrategySpec, bars: pd.DataFrame, split: float = 0.7, **kwargs: float
) -> tuple[BacktestResult, BacktestResult]:
    """Backtest the first `split` of history and the held-out remainder separately.

    Judge a strategy on the second result: it is the part no tuning has seen.
    """
    if not 0 < split < 1:
        raise ValueError(f"split must be between 0 and 1, got {split}")
    cut = int(len(bars) * split)
    return run_backtest(spec, bars.iloc[:cut], **kwargs), run_backtest(spec, bars.iloc[cut:], **kwargs)


def split_locked(bars: pd.DataFrame, holdout_start: str | pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fixed-date split: dev = bars strictly before `holdout_start`, holdout = on/after.

    Unlike a moving percentage split, adding new sessions grows the holdout and never leaks
    past holdout bars back into development.
    """
    cutoff = pd.Timestamp(holdout_start)
    if bars.index.tz is not None:
        cutoff = cutoff.tz_convert(bars.index.tz) if cutoff.tz is not None else cutoff.tz_localize(bars.index.tz)
    elif cutoff.tz is not None:
        cutoff = cutoff.tz_localize(None)
    dev = bars[bars.index < cutoff]
    holdout = bars[bars.index >= cutoff]
    if dev.empty:
        raise ValueError(f"no development bars before holdout_start={holdout_start}")
    if holdout.empty:
        raise ValueError(f"no holdout bars on/after holdout_start={holdout_start}")
    return dev, holdout


def walk_forward_locked(
    spec: StrategySpec, bars: pd.DataFrame, holdout_start: str | pd.Timestamp, **kwargs: float
) -> tuple[BacktestResult, BacktestResult]:
    """Walk-forward backtest using a fixed calendar cutoff instead of a moving fraction.

    Computes causal target signals on the full history before slicing so long-lookback indicators
    (e.g. 200-day SMA) warm up on pre-holdout bars instead of staying NaN on short holdouts.
    """
    dev, holdout = split_locked(bars, holdout_start)
    full_target = target_positions(spec, bars)
    return (
        run_backtest(spec, dev, target=full_target.loc[dev.index], **kwargs),
        run_backtest(spec, holdout, target=full_target.loc[holdout.index], **kwargs),
    )
