"""Backtest a StrategySpec with backtesting.py. Signal at bar close, fill at next bar open."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy

from trader.strategies._calendar import is_trading_day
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
    entry_dates: tuple[str, ...] = field(default=(), compare=False, repr=False)
    gap_filtered_trades: int = 0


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


def missing_trading_days(bars: pd.DataFrame) -> tuple[pd.Timestamp, ...]:
    """Return sorted NYSE trading days completely absent between the first and last bar dates."""
    if bars.empty:
        return ()
    idx = pd.DatetimeIndex(bars.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    present = set(idx.normalize())
    if len(present) < 2:
        return ()
    first_d, last_d = min(present), max(present)
    expected = pd.bdate_range(first_d, last_d)
    return tuple(d for d in expected if d not in present and is_trading_day(d))


def trade_spans_gap(
    entry_ts: pd.Timestamp,
    exit_ts: pd.Timestamp,
    missing_days: Sequence[pd.Timestamp],
) -> bool:
    """True when a trade was held across an expected NYSE trading day missing from the price data."""
    if not missing_days:
        return False
    e0 = pd.Timestamp(entry_ts)
    e1 = pd.Timestamp(exit_ts)
    if e0.tzinfo is not None:
        e0 = e0.tz_localize(None)
    if e1.tzinfo is not None:
        e1 = e1.tz_localize(None)
    d0, d1 = e0.normalize(), e1.normalize()
    if d1 <= d0:
        return False
    pos = bisect_right(missing_days, d0)
    return pos < len(missing_days) and missing_days[pos] < d1


def run_backtest(
    spec: StrategySpec,
    bars: pd.DataFrame,
    cash: float = DEFAULT_CASH,
    cost_bps: float = DEFAULT_COST_BPS,
    target: pd.Series | None = None,
    filter_missing_days: bool = True,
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
    trades_df = stats["_trades"]
    daily = stats["_equity_curve"]["Equity"].resample("1D").last().dropna().pct_change().dropna()

    gap_filtered = 0
    return_pct = _number(stats["Return [%]"])
    sharpe = _number(stats["Sharpe Ratio"])
    max_drawdown_pct = _number(stats["Max. Drawdown [%]"])
    profit_factor = _number(stats["Profit Factor"])

    if filter_missing_days and len(trades_df) > 0:
        missing = missing_trading_days(bars)
        if missing:
            spans = [
                trade_spans_gap(et, xt, missing)
                for et, xt in zip(trades_df["EntryTime"], trades_df["ExitTime"])
            ]
            gap_filtered = sum(spans)
            if gap_filtered > 0:
                dropped_df = trades_df[spans]
                trades_df = trades_df[[not s for s in spans]]
                daily_clean = daily.copy()
                d_norm = pd.DatetimeIndex(daily_clean.index).normalize()
                for et, xt in zip(dropped_df["EntryTime"], dropped_df["ExitTime"]):
                    e0 = pd.Timestamp(et).tz_localize(None).normalize() if pd.Timestamp(et).tzinfo else pd.Timestamp(et).normalize()
                    e1 = pd.Timestamp(xt).tz_localize(None).normalize() if pd.Timestamp(xt).tzinfo else pd.Timestamp(xt).normalize()
                    daily_clean.loc[(d_norm > e0) & (d_norm <= e1)] = 0.0
                daily = daily_clean
                arr = daily.to_numpy(dtype=float)
                eq = np.cumprod(1.0 + np.clip(arr, -0.999, None)) if len(arr) else np.array([1.0])
                return_pct = float(eq[-1] - 1.0) * 100.0
                peaks = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
                max_drawdown_pct = -float(np.max((peaks - eq) / peaks) * 100.0) if len(eq) else 0.0
                sd = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
                sharpe = float(math.sqrt(252.0) * daily.mean() / sd) if sd > 1e-12 else 0.0

    trade_returns = trades_df["ReturnPct"] * 100
    wins, losses = trade_returns[trade_returns > 0], -trade_returns[trade_returns < 0]
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    n_trades = int(len(trades_df))
    win_rate_pct = float(len(wins) / n_trades * 100.0) if n_trades else 0.0
    if gap_filtered > 0:
        gross_loss = float(losses.sum())
        profit_factor = float(wins.sum() / gross_loss) if gross_loss > 0 else (float("inf") if len(wins) else 0.0)
    entry_dates = tuple(pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in trades_df["EntryTime"]) if n_trades else ()
    return BacktestResult(
        strategy=spec.name,
        start=bars.index[0],
        end=bars.index[-1],
        bars=len(bars),
        return_pct=return_pct,
        buy_hold_pct=_number(stats["Buy & Hold Return [%]"]),
        sharpe=sharpe,
        max_drawdown_pct=max_drawdown_pct,
        trades=n_trades,
        win_rate_pct=win_rate_pct,
        exposure_pct=_number(stats["Exposure Time [%]"]),
        avg_win_pct=avg_win,
        avg_loss_pct=avg_loss,
        payoff_ratio=avg_win / avg_loss if avg_loss > 0 else 0.0,
        worst_trade_pct=float(losses.max()) if len(losses) else 0.0,
        expectancy_pct=float(trade_returns.mean()) if len(trade_returns) else 0.0,
        profit_factor=profit_factor,
        worst_day_pct=float(daily.min() * 100) if len(daily) else 0.0,
        daily_returns=daily,
        trade_returns=tuple(float(x) for x in trades_df["ReturnPct"]),
        entry_dates=entry_dates,
        gap_filtered_trades=gap_filtered,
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
