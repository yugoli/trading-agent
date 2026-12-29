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


def test_missing_trading_days_filters_gap_spanning_trades_and_ignores_holidays():
    from trader.backtest import missing_trading_days

    # Dec 31, Jan 2 (Jan 1 holiday), Jan 5, [missing Jan 6], Jan 7, Jan 8, Jan 9
    dates = pd.DatetimeIndex(
        ["2025-12-31", "2026-01-02", "2026-01-05", "2026-01-07", "2026-01-08", "2026-01-09"],
        tz="America/New_York",
    )
    # Artificial +50% jump across missing Jan 6 while held, plus clean trade Jan 8 -> Jan 9
    closes = [100.0, 100.0, 100.0, 150.0, 151.0, 152.0]
    bars = pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1_000_000},
        index=dates,
    )
    missing = missing_trading_days(bars)
    # Jan 1 is New Year's Day (NYSE holiday), so ONLY Jan 6 is a missing trading day
    assert [str(d.date()) for d in missing] == ["2026-01-06"]

    # Signal 1 on Jan 2 -> fills Jan 5 open (100), holds across missing Jan 6, exits Jan 8 open (151)
    # Clean trade: signal 1 on Jan 8 -> fills Jan 9 open (152) and finalizes
    def sig(b: pd.DataFrame) -> pd.Series:
        s = pd.Series(0.0, index=b.index)
        s.iloc[1] = 1.0  # Jan 2 -> enters Jan 5
        s.iloc[2] = 1.0  # Jan 5 -> holds across missing Jan 6
        s.iloc[4] = 1.0  # Jan 8 -> clean trade
        return s

    spec = StrategySpec("gap_test", "test", "1d", sig, edge="test")
    raw = run_backtest(spec, bars, cost_bps=0.0, filter_missing_days=False)
    clean = run_backtest(spec, bars, cost_bps=0.0, filter_missing_days=True)
    assert raw.return_pct > 40.0
    assert clean.gap_filtered_trades == 1
    assert clean.trades == raw.trades - 1
    assert clean.return_pct < 5.0

    # NYSE holiday (MLK Day 2026-01-19) must NOT be treated as a missing trading day
    hol_dates = pd.DatetimeIndex(["2026-01-16", "2026-01-20", "2026-01-21"], tz="America/New_York")
    hol_bars = pd.DataFrame(
        {"Open": [100.0, 101.0, 102.0], "High": [100.0, 101.0, 102.0], "Low": [100.0, 101.0, 102.0], "Close": [100.0, 101.0, 102.0], "Volume": 1000},
        index=hol_dates,
    )
    assert missing_trading_days(hol_bars) == ()
