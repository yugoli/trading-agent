import pandas as pd
import pytest

from tests.conftest import make_bars
from trader import strategies  # noqa: F401
from trader.backtest import run_backtest, walk_forward
from trader.bars import BarsError, completed_bars, validate_bars
from trader.strategy import REGISTRY, StrategySpec

ALWAYS_IN = StrategySpec("always_in", "test", "5m", lambda b: pd.Series(1.0, index=b.index))
NEVER_IN = StrategySpec("never_in", "test", "5m", lambda b: pd.Series(0.0, index=b.index))


def test_never_in_makes_no_trades(bars):
    r = run_backtest(NEVER_IN, bars)
    assert r.trades == 0
    assert r.return_pct == pytest.approx(0.0)


def test_always_in_tracks_buy_and_hold():
    up = make_bars(days=10, drift=0.02, seed=3)
    r = run_backtest(ALWAYS_IN, up, cost_bps=0)
    assert r.trades == 1
    assert r.return_pct > 0
    assert r.return_pct == pytest.approx(r.buy_hold_pct, abs=1.0)


def test_costs_reduce_return():
    b = make_bars(days=10, seed=4)
    free = run_backtest(REGISTRY["sma_cross"], b, cost_bps=0)
    costly = run_backtest(REGISTRY["sma_cross"], b, cost_bps=20)
    assert free.trades > 0
    assert costly.return_pct < free.return_pct


def test_walk_forward_splits_without_overlap(bars):
    ins, out = walk_forward(REGISTRY["orb"], bars, split=0.7)
    assert ins.end < out.start
    assert ins.bars + out.bars == len(bars)


def test_walk_forward_rejects_bad_split(bars):
    with pytest.raises(ValueError):
        walk_forward(REGISTRY["orb"], bars, split=1.5)


def test_validate_bars_rejects_missing_column(bars):
    with pytest.raises(BarsError, match="columns"):
        validate_bars(bars.drop(columns=["Volume"]))


def test_validate_bars_rejects_unsorted(bars):
    with pytest.raises(BarsError, match="sorted"):
        validate_bars(bars.iloc[::-1])


def test_validate_bars_rejects_naive_tz(bars):
    with pytest.raises(BarsError, match="timezone"):
        validate_bars(bars.tz_localize(None))


def test_validate_bars_rejects_nan(bars):
    bad = bars.copy()
    bad.iloc[3, 0] = float("nan")
    with pytest.raises(BarsError, match="NaN"):
        validate_bars(bad)


def test_validate_bars_rejects_empty(bars):
    with pytest.raises(BarsError, match="empty"):
        validate_bars(bars.iloc[:0])


def test_completed_bars_drops_partial_bucket():
    one_min = make_bars(days=1, freq="1min")
    # 9:30..9:42 inclusive = 13 one-minute bars -> two full 5m bars, third partial
    out = completed_bars(one_min.iloc[:13], "5m")
    assert len(out) == 2
    assert out.index[-1].strftime("%H:%M") == "09:35"
    assert out["High"].iloc[0] == one_min["High"].iloc[:5].max()
    assert out["Volume"].iloc[0] == 5000.0


def test_completed_bars_keeps_full_bucket():
    one_min = make_bars(days=1, freq="1min")
    out = completed_bars(one_min.iloc[:15], "5m")
    assert len(out) == 3
