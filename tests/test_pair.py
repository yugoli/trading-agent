"""Signed strategies on a long/inverse ETF pair (e.g. TQQQ/SQQQ)."""

import pandas as pd
import pytest

from tests.conftest import make_bars
from trader import strategies  # noqa: F401
from trader.pair import PairError, run_pair_backtest, walk_forward_pair
from trader.strategy import REGISTRY, StrategyError, StrategySpec, target_positions


def _constant(value: float) -> StrategySpec:
    return StrategySpec("const", "test", "5m", lambda b: pd.Series(value, index=b.index), edge="test", signed=True)


@pytest.fixture
def pair():
    return make_bars(days=10, seed=21, drift=0.01), make_bars(days=10, seed=22, drift=-0.01)


def test_unsigned_strategy_still_rejects_negative(bars):
    spec = StrategySpec("neg", "test", "5m", lambda b: pd.Series(-1.0, index=b.index), edge="test")
    with pytest.raises(StrategyError, match="range"):
        target_positions(spec, bars)


def test_signed_strategy_allows_minus_one_but_not_beyond(bars):
    assert target_positions(_constant(-1.0), bars).min() == -1.0
    with pytest.raises(StrategyError, match="range"):
        target_positions(_constant(-1.5), bars)


def test_flat_makes_no_trades(pair):
    r = run_pair_backtest(_constant(0.0), *pair, cost_bps=0)
    assert r.trades == 0 and r.return_pct == pytest.approx(0.0)


def test_always_long_tracks_long_leg(pair):
    long_bars, short_bars = pair
    r = run_pair_backtest(_constant(1.0), long_bars, short_bars, cost_bps=0)
    expected = (long_bars["Close"].iloc[-1] / long_bars["Open"].iloc[1] - 1) * 100
    assert r.trades == 1
    assert r.return_pct == pytest.approx(expected, rel=1e-9)


def test_always_short_tracks_inverse_leg(pair):
    long_bars, short_bars = pair
    r = run_pair_backtest(_constant(-1.0), long_bars, short_bars, cost_bps=0)
    expected = (short_bars["Close"].iloc[-1] / short_bars["Open"].iloc[1] - 1) * 100
    assert r.return_pct == pytest.approx(expected, rel=1e-9)


def test_costs_reduce_return(pair):
    free = run_pair_backtest(REGISTRY["orb_pair"], *pair, cost_bps=0)
    costly = run_pair_backtest(REGISTRY["orb_pair"], *pair, cost_bps=20)
    assert free.trades > 0
    assert costly.return_pct < free.return_pct


def test_rejects_unsigned_strategy(pair):
    with pytest.raises(PairError, match="signed"):
        run_pair_backtest(REGISTRY["orb"], *pair)


def test_rejects_non_overlapping_bars(pair):
    long_bars, short_bars = pair
    with pytest.raises(PairError, match="overlap"):
        run_pair_backtest(_constant(1.0), long_bars.iloc[:100], short_bars.iloc[200:])


def test_walk_forward_pair_splits(pair):
    ins, out = walk_forward_pair(REGISTRY["orb_pair"], *pair, split=0.7)
    assert ins.end < out.start
    assert ins.bars + out.bars == len(pair[0])


# --- the friend's ORB on TQQQ/SQQQ --------------------------------------------


def _day(closes: list[float]) -> pd.DataFrame:
    """One session of 5m bars from a list of closes, padded with the last close."""
    idx = pd.date_range("2026-01-05 09:30", "2026-01-05 15:55", freq="5min", tz="America/New_York")
    closes = (closes + [closes[-1]] * len(idx))[: len(idx)]
    opens = [100.0] + closes[:-1]
    return pd.DataFrame(
        {
            "Open": opens,
            "High": [max(o, c) + 0.01 for o, c in zip(opens, closes)],
            "Low": [min(o, c) - 0.01 for o, c in zip(opens, closes)],
            "Close": closes,
            "Volume": 1000.0,
        },
        index=idx,
    )


def _signal(closes: list[float]) -> list[float]:
    return target_positions(REGISTRY["orb_pair"], _day(closes)).tolist()


OPENING_RANGE = [100.0, 100.2, 99.8]  # high 100.21, low 99.79


def test_orb_pair_stop_then_fresh_reentry_on_other_side():
    # 9:45 break up -> long; 9:50 stopped; 9:55 back inside (re-arms); 10:00 break down -> short; 10:05 2% target
    out = _signal(OPENING_RANGE + [100.5, 98.9, 100.0, 99.5, 97.4, 98.0])
    assert out[:9] == [0, 0, 0, 1, 0, 0, -1, 0, 0]
    assert set(out[9:]) == {0}


def test_orb_pair_no_reentry_without_returning_inside():
    # stopped below the range, never comes back inside -> no fresh breakout -> no second trade
    out = _signal(OPENING_RANGE + [100.5, 98.9, 98.5, 98.0])
    assert out[3] == 1 and set(out[4:]) == {0}


def test_orb_pair_no_second_trade_after_target():
    out = _signal(OPENING_RANGE + [100.5, 103.6, 100.0, 99.0])
    assert out[3] == 1 and set(out[4:]) == {0}


def test_orb_pair_short_side():
    out = _signal(OPENING_RANGE + [99.5, 99.4])
    assert out[3] == -1 and out[4] == -1


def test_orb_pair_flat_before_close():
    out = _signal(OPENING_RANGE + [100.5, 100.8])  # long, never stopped or hit target
    first_flat = pd.Timestamp("2026-01-05 15:45").time()
    idx = _day(OPENING_RANGE).index
    held_late = [v for t, v in zip(idx.time, out) if t >= first_flat]
    assert out[4] == 1 and set(held_late) == {0}


def test_orb_pair_no_reentry_after_cutoff():
    # long 11:20, stopped 11:35, inside 11:40, break down 11:45: too late for a re-entry
    flat_until_1120 = OPENING_RANGE + [100.0] * (22 - len(OPENING_RANGE))  # bars 9:30..11:15
    out = _signal(flat_until_1120 + [100.5, 100.4, 100.3, 98.9, 100.0, 99.5])
    assert out[22] == 1
    assert set(out[25:]) == {0}
