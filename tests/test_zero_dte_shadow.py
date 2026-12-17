"""Tests for the read-only SPXW / SPY 0DTE credit spread shadow runner."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from trader.zero_dte_shadow import (
    COMMISSION_PER_LEG,
    ChainSnapshot,
    OptionQuote,
    ShadowLedger,
    build_spread,
    evaluate_regime,
    mark_position,
    open_shadow_position,
    pick_short_strike,
    settle_position_at_expiry,
    strategy_defaults,
)


def _sample_chain(spot: float = 6950.0) -> ChainSnapshot:
    puts = [
        OptionQuote("SPXW_P6870", "put", 6870.0, 0.30, 0.45, 0.22, -0.05),
        OptionQuote("SPXW_P6900", "put", 6900.0, 0.80, 1.00, 0.20, -0.11),
        OptionQuote("SPXW_P6920", "put", 6920.0, 2.20, 2.40, 0.18, -0.20),
        OptionQuote("SPXW_P6935", "put", 6935.0, 4.50, 4.80, 0.17, -0.32),
    ]
    calls = [
        OptionQuote("SPXW_C6965", "call", 6965.0, 4.20, 4.50, 0.16, 0.33),
        OptionQuote("SPXW_C6980", "call", 6980.0, 2.10, 2.30, 0.15, 0.21),
        OptionQuote("SPXW_C7000", "call", 7000.0, 0.70, 0.90, 0.15, 0.10),
        OptionQuote("SPXW_C7030", "call", 7030.0, 0.25, 0.40, 0.16, 0.04),
    ]
    return ChainSnapshot(
        ts="2026-12-15T12:15:00-05:00",
        underlying="^SPX",
        expiry="2026-12-15",
        spot=spot,
        minutes_to_expiry=225.0,
        puts=puts,
        calls=calls,
    )


def test_pick_short_and_build_spread():
    snap = _sample_chain()
    sp = pick_short_strike(snap.puts, target_abs_delta=0.20)
    assert sp is not None and sp.strike == 6920.0

    ps = build_spread(snap, "put_spread", width=50.0)
    assert ps is not None
    assert ps.short_put.strike == 6920.0
    assert ps.long_put.strike == 6870.0
    # natural credit = short bid (2.20) - long ask (0.45) = 1.75
    assert ps.entry_credit == pytest.approx(1.75)
    assert ps.width == 50.0

    ic = build_spread(snap, "iron_condor", width=50.0)
    assert ic is not None
    assert ic.num_legs == 4
    # put (2.20 - 0.45 = 1.75) + call (2.10 - 0.40 = 1.70) = 3.45
    assert ic.entry_credit == pytest.approx(3.45)


def test_stop_and_slippage_shock():
    snap = _sample_chain()
    ps = build_spread(snap, "put_spread", width=50.0)
    assert ps is not None
    pos = open_shadow_position("trend_put", ps, snap, stop_mult=1.5, reason="test")
    assert pos.entry_commission_usd == pytest.approx(2 * COMMISSION_PER_LEG)

    # Stop triggers when debit >= 1.75 * (1 + 1.5) = 4.375
    # Create adverse quote: short ask = 5.00, long bid = 0.50 -> debit = 4.50
    adverse = ChainSnapshot(
        ts="2026-12-15T13:00:00-05:00",
        underlying="^SPX",
        expiry="2026-12-15",
        spot=6915.0,
        minutes_to_expiry=180.0,
        puts=[
            OptionQuote("SPXW_P6870", "put", 6870.0, 0.50, 0.70, 0.25, -0.10),
            OptionQuote("SPXW_P6920", "put", 6920.0, 4.70, 5.00, 0.24, -0.45),
        ],
        calls=[],
    )
    pos, evt = mark_position(pos, adverse, slippage_shock=0.50)
    assert evt == "stop"
    assert pos.status == "stopped"
    assert pos.close_debit == pytest.approx(4.50)
    # pnl = (1.75 - 4.50) * 100 - 4.80 = -279.80
    assert pos.pnl_usd == pytest.approx(-279.80)
    # shocked pnl = -279.80 - 50.00 = -329.80
    assert pos.shocked_pnl_usd == pytest.approx(-329.80)


def test_fade_no_stop_and_expiry_settlement():
    snap = _sample_chain()
    cs = build_spread(snap, "call_spread", width=50.0)
    assert cs is not None
    pos = open_shadow_position("reversal_fade", cs, snap, stop_mult=None, reason="fade")
    # Even huge debit does not trigger stop on fade
    adverse = ChainSnapshot(
        ts="2026-12-15T14:00:00-05:00",
        underlying="^SPX",
        expiry="2026-12-15",
        spot=6995.0,
        minutes_to_expiry=120.0,
        puts=[],
        calls=[
            OptionQuote("SPXW_C6980", "call", 6980.0, 18.0, 19.0, 0.25, 0.70),
            OptionQuote("SPXW_C7030", "call", 7030.0, 1.0, 1.5, 0.25, 0.10),
        ],
    )
    pos, evt = mark_position(pos, adverse)
    assert evt is None
    assert pos.status == "open"

    # Settle OTM at 6970 -> keep full credit minus entry commission
    settle_position_at_expiry(pos, close_spot=6970.0, ts="2026-12-15T16:00:00-05:00")
    assert pos.status == "expired"
    assert pos.close_debit == 0.0
    assert pos.pnl_usd == pytest.approx(pos.entry_credit * 100 - 2.40)


def test_evaluate_regime_trend_and_range():
    # Uptrend above opening range
    idx = pd.date_range("2026-12-15 09:30", periods=45, freq="1min")
    prices = [6900.0 + i * 0.5 for i in range(45)]
    bars = pd.DataFrame({"Open": prices, "High": [p + 0.5 for p in prices], "Low": [p - 0.5 for p in prices], "Close": prices}, index=idx)
    reg = evaluate_regime(bars)
    names = [s for s, _ in reg.triggered]
    assert "trend_put" in names

    # Flat range
    flat = [6900.0 + (1.0 if i % 2 == 0 else -1.0) for i in range(45)]
    bars_flat = pd.DataFrame({"Open": flat, "High": [p + 1.0 for p in flat], "Low": [p - 1.0 for p in flat], "Close": flat}, index=idx)
    reg_flat = evaluate_regime(bars_flat)
    names_flat = [s for s, _ in reg_flat.triggered]
    assert "range_condor" in names_flat


def test_ledger_roundtrip(tmp_path):
    snap = _sample_chain()
    ps = build_spread(snap, "put_spread", width=50.0)
    assert ps is not None
    pos = open_shadow_position("trend_put", ps, snap, stop_mult=1.5, reason="test")
    ledger = ShadowLedger(tmp_path / "ledger.jsonl", tmp_path / "state.json")
    ledger.save_positions([pos])
    loaded = ledger.load_positions()
    assert len(loaded) == 1
    assert loaded[0].pos_id == pos.pos_id
    assert strategy_defaults("reversal_fade", 0.8) == ("call_spread", None)
    assert strategy_defaults("reversal_fade", -0.8) == ("put_spread", None)
