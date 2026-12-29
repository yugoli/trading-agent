"""Tests for the PM-discipline layer: asymmetry stats, sizing, verdicts, drawdown invalidation."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_bars
from trader import strategies  # noqa: F401
from trader.backtest import run_backtest
from trader.risk import OrderIntent, RiskLimits, RiskState, check
from trader.sizing import half_kelly, position_fraction, risk_based_fraction
from trader.strategy import REGISTRY, StrategyError, register
from trader.verdict import correlated_pairs, judge


@pytest.fixture(scope="module")
def result():
    return run_backtest(REGISTRY["sma_cross"], make_bars(days=30, seed=11), cost_bps=0)


def test_trade_stats_present_and_consistent(result):
    assert result.trades > 5
    assert result.avg_win_pct > 0 and result.avg_loss_pct > 0
    assert result.payoff_ratio == pytest.approx(result.avg_win_pct / result.avg_loss_pct)
    assert result.worst_trade_pct >= result.avg_loss_pct
    assert result.worst_day_pct <= 0
    expected = result.win_rate_pct / 100 * result.avg_win_pct - (1 - result.win_rate_pct / 100) * result.avg_loss_pct
    assert result.expectancy_pct == pytest.approx(expected, abs=0.02)
    assert isinstance(result.daily_returns, pd.Series) and len(result.daily_returns) > 10


def test_every_strategy_names_its_edge():
    for spec in REGISTRY.values():
        assert spec.edge.strip(), f"{spec.name} has no stated edge"


def test_register_rejects_missing_edge():
    with pytest.raises(StrategyError, match="edge"):
        register("no_edge", source="test", timeframe="5m", edge="  ")(lambda bars: bars["Close"])


# --- sizing ---------------------------------------------------------------


def test_half_kelly_zero_without_edge():
    assert half_kelly(win_rate=0.4, payoff=1.0) == 0.0
    assert half_kelly(win_rate=0.5, payoff=0.0) == 0.0


def test_half_kelly_value():
    # full Kelly = 0.5 - 0.5/2 = 0.25 -> half = 0.125
    assert half_kelly(win_rate=0.5, payoff=2.0) == pytest.approx(0.125)


def test_risk_based_fraction():
    # risk 1% of equity, worst loss 20% of position -> 5% position (the skill's own example)
    assert risk_based_fraction(risk_per_trade=0.01, loss_at_stop_pct=20.0) == pytest.approx(0.05)
    assert risk_based_fraction(risk_per_trade=0.01, loss_at_stop_pct=0.0) == 0.0


def test_position_fraction_zero_when_expectancy_negative(result):
    loser = dataclasses.replace(result, win_rate_pct=30.0, payoff_ratio=1.0)
    assert position_fraction(loser) == 0.0


def test_position_fraction_capped_and_loss_limited(result):
    winner = dataclasses.replace(
        result, win_rate_pct=60.0, payoff_ratio=2.0, avg_loss_pct=1.0, worst_trade_pct=4.0
    )
    # risk-based: 1% / 4% = 0.25; half-Kelly stake 0.2 / 1% avg loss = 20x -> risk-based binds
    assert position_fraction(winner, risk_per_trade=0.01) == pytest.approx(0.25)
    assert position_fraction(winner, risk_per_trade=0.5) == 1.0


def test_position_fraction_rejects_bad_risk(result):
    with pytest.raises(ValueError):
        position_fraction(result, risk_per_trade=0.0)


# --- verdict --------------------------------------------------------------


def _shape(result, **changes):
    base = dict(return_pct=5.0, trades=50, profit_factor=1.5, expectancy_pct=0.1)
    return dataclasses.replace(result, **{**base, **changes})


def test_verdict_paper_when_all_gates_pass(result):
    verdict = judge(_shape(result), _shape(result))
    assert verdict.label == "paper" and verdict.reasons == ()


@pytest.mark.parametrize(
    "ins,out,reason",
    [
        (dict(return_pct=-1.0), {}, "in-sample"),
        ({}, dict(return_pct=-1.0), "holdout return"),
        ({}, dict(trades=10), "trades"),
        ({}, dict(profit_factor=1.05), "profit factor"),
        ({}, dict(expectancy_pct=-0.01), "expectancy"),
    ],
)
def test_verdict_pass_names_the_failed_gate(result, ins, out, reason):
    verdict = judge(_shape(result, **ins), _shape(result, **out))
    assert verdict.label == "pass"
    assert any(reason in r for r in verdict.reasons)


def test_correlated_pairs_flags_same_bet():
    days = pd.date_range("2026-01-01", periods=60)
    steps = np.arange(60)
    a = pd.Series(np.sin(steps) * 0.01, index=days)
    returns = {"a": a, "b": a * 1.1 + 0.001, "c": pd.Series(np.cos(steps * 2.3) * 0.01, index=days)}
    pairs = correlated_pairs(returns, threshold=0.6)
    assert [(x, y) for x, y, _ in pairs] == [("a", "b")]


# --- drawdown invalidation -------------------------------------------------


def test_drawdown_limit_blocks_new_entries_but_not_exits():
    limits = RiskLimits(1000, 50, 10, 120, max_drawdown_usd=100)
    state = RiskState(day_pnl_usd=0.0, orders_today=0, position_usd=0.0, kill_switch=False, drawdown_usd=100.0)
    blocked = check(OrderIntent("SPY", "buy", 100.0, 1.0), state, limits)
    assert not blocked.allowed and "drawdown" in blocked.reason
    assert check(OrderIntent("SPY", "sell", 100.0, 1.0), state, limits).allowed


def test_judge_pooled_passes_low_frequency_basket_and_rejects_outlier(result):
    from trader.report import resolve_symbols
    from trader.verdict import judge_pooled

    # Each symbol has only 10 holdout trades (<30 individually), but 4 symbols = 40 pooled trades
    good = _shape(result, return_pct=4.0, trades=10, win_rate_pct=60.0, avg_win_pct=2.0, avg_loss_pct=1.0, expectancy_pct=0.8)
    v = judge_pooled([(good, good)] * 4)
    assert v.label == "paper" and v.reasons == ()

    # One lucky winner + three losers should fail the >=50% profitable-symbols gate
    bad = _shape(result, return_pct=-1.0, trades=10, win_rate_pct=40.0, avg_win_pct=1.0, avg_loss_pct=1.0, expectancy_pct=-0.2)
    lucky = _shape(result, return_pct=20.0, trades=10, win_rate_pct=80.0, avg_win_pct=3.0, avg_loss_pct=1.0, expectancy_pct=2.2)
    v_outlier = judge_pooled([(good, lucky), (good, bad), (good, bad), (good, bad)])
    assert v_outlier.label == "pass"
    assert any("symbols profitable" in r for r in v_outlier.reasons)

    # Universe preset expansion
    core = resolve_symbols("@core,SPY")
    assert "SPY" in core and "TLT" in core and len(core) == len(set(core))
    with pytest.raises(ValueError, match="unknown universe"):
        resolve_symbols("@doesnotexist")


def test_judge_pooled_rejects_few_distinct_entry_dates(result):
    from trader.verdict import judge_pooled

    # 8 correlated ETFs entering on the exact same 7 dates = 56 trades, but only 7 independent dates -> PASS
    same_7 = tuple(f"2026-07-0{i}" for i in range(1, 8))
    clustered = _shape(
        result, return_pct=4.0, trades=7, win_rate_pct=71.0, avg_win_pct=2.0, avg_loss_pct=1.0,
        expectancy_pct=1.0, entry_dates=same_7,
    )
    v_clustered = judge_pooled([(clustered, clustered)] * 8)
    assert v_clustered.label == "pass"
    assert any("distinct pooled entry dates" in r for r in v_clustered.reasons)

    # 4 symbols entering across 20 distinct calendar dates -> PAPER
    spread = [
        _shape(
            result, return_pct=4.0, trades=8, win_rate_pct=62.5, avg_win_pct=2.0, avg_loss_pct=1.0,
            expectancy_pct=0.8, entry_dates=tuple(f"2026-07-{k * 5 + j + 1:02d}" for j in range(8)),
        )
        for k in range(4)
    ]
    v_spread = judge_pooled([(s, s) for s in spread])
    assert v_spread.label == "paper" and v_spread.reasons == ()
