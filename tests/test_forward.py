"""Tests for unified forward-vs-backtest scoreboard, retired-sleeve rollup, and replay parity."""

from __future__ import annotations

import pandas as pd
import pytest

from tests.conftest import make_bars
from trader import strategies  # noqa: F401
from trader.deploy import Deployment
from trader.forward import (
    audit_forward,
    forward_audit_to_dict,
    reconstruct_round_trips,
    render_forward_audit,
    replay_signal_parity,
)
from trader.journal import Journal
from trader.strategy import REGISTRY, target_positions


def test_forward_audit_includes_live_and_retired_sleeves_with_replay_parity(tmp_path):
    bars = make_bars(days=30, drift=0.03, seed=7)
    spec = REGISTRY["sma_cross"]
    sig = target_positions(spec, bars)

    j = Journal(tmp_path / "journal.db")
    # Simulate LIVE sleeve (sma_cross / SPY) following the first 2 exact replay buy/sell round trips
    vals = sig.to_numpy(dtype=float)
    events: list[tuple[pd.Timestamp, str, float]] = []
    for i in range(1, len(vals)):
        if vals[i - 1] == 0.0 and vals[i] > 0.0:
            events.append((bars.index[i], "buy", float(bars["Close"].iloc[i])))
        elif vals[i - 1] > 0.0 and vals[i] == 0.0:
            events.append((bars.index[i], "sell", float(bars["Close"].iloc[i])))
    assert len(events) >= 4

    for k, (ts, side, px) in enumerate(events[:4]):
        oid = f"live-{k}"
        j.record_order_ref(oid, "SPY", "sma_cross", side, ts.isoformat(), px, order_type="market")
        j.upsert_fill(oid, ts.isoformat(), "SPY", "sma_cross", side, px, 10.0, ts.isoformat(), bar_ts=ts.isoformat(), signal_price=px)

    # Simulate RETIRED sleeve (orb / QQQ) that lost money + had an unfilled limit order (adverse selection)
    j.record_order_ref("ret-1", "QQQ", "orb", "buy", "2026-12-01T14:45:00+00:00", 500.0, order_type="limit", limit_price=500.0)
    j.upsert_fill("ret-1", "2026-12-01T14:45:00+00:00", "QQQ", "orb", "buy", 500.0, 2.0, "2026-12-01T14:45:05+00:00", signal_price=500.0)
    j.record_order_ref("ret-2", "QQQ", "orb", "sell", "2026-12-01T20:50:00+00:00", 490.0, order_type="market")
    j.upsert_fill("ret-2", "2026-12-01T20:50:00+00:00", "QQQ", "orb", "sell", 490.0, 2.0, "2026-12-01T20:50:05+00:00", signal_price=490.0)
    j.record_unfilled(
        "ret-miss", "2026-12-02T14:45:00+00:00", "QQQ", "orb", "buy", "expired",
        order_type="limit", limit_price=500.0, followup_price=506.0,
    )

    deployments = (Deployment("sma_cross", "SPY", 0.25),)

    def _loader(sym: str, tf: str, sess: str):
        return bars if sym == "SPY" else None

    audit = audit_forward(j, deployments, bar_loader=_loader, cost_bps=2.0)
    by_key = {(s.strategy, s.symbol): s for s in audit.sleeves}
    assert ("sma_cross", "SPY") in by_key and ("orb", "QQQ") in by_key

    live_s = by_key[("sma_cross", "SPY")]
    ret_s = by_key[("orb", "QQQ")]
    assert live_s.status == "LIVE"
    assert live_s.trades == 2
    assert live_s.bt_stretch_pct is not None
    assert live_s.parity is not None and live_s.parity.parity_pct == pytest.approx(100.0)

    assert ret_s.status == "RETIRED"
    assert ret_s.trades == 1 and ret_s.total_pnl_usd == pytest.approx(-20.0)
    assert ret_s.fill_rate is not None and ret_s.fill_rate.adverse_selection_flag is True
    assert any("ADVERSE_LIM" in f for f in ret_s.flags)

    # Combined rollup honestly includes the retired sleeve's -$20 loss
    assert audit.retired_rollup.total_pnl_usd == pytest.approx(-20.0)
    assert audit.combined_rollup.trades == audit.live_rollup.trades + audit.retired_rollup.trades
    assert audit.combined_rollup.total_pnl_usd == pytest.approx(
        audit.live_rollup.total_pnl_usd + audit.retired_rollup.total_pnl_usd, abs=0.01
    )

    rendered = render_forward_audit(audit)
    assert "LIVE" in rendered and "RETIRED" in rendered and "COMBINED (live+retired)" in rendered
    assert "ADVERSE_LIM" in rendered
    payload = forward_audit_to_dict(audit)
    assert len(payload["sleeves"]) == 2


def test_reconstruct_round_trips_handles_partial_fills_and_open_qty():
    from trader.slippage import SlippageRecord

    recs = [
        SlippageRecord("1", "2026-12-01T14:30:00Z", "SPY", "orb", "buy", None, 100.0, 100.0, 100.0, 4.0, "2026-12-01T14:30:01Z", 0.0, 0.0),
        SlippageRecord("2", "2026-12-01T15:00:00Z", "SPY", "orb", "buy", None, 110.0, 110.0, 110.0, 4.0, "2026-12-01T15:00:01Z", 0.0, 0.0),
        SlippageRecord("3", "2026-12-01T16:00:00Z", "SPY", "orb", "sell", None, 115.5, 115.5, 115.5, 6.0, "2026-12-01T16:00:01Z", 0.0, 0.0),
    ]
    trades, open_qty = reconstruct_round_trips(recs)
    assert len(trades) == 1
    assert open_qty == pytest.approx(2.0)
    assert trades[0].entry_price == pytest.approx(105.0)
    assert trades[0].return_pct == pytest.approx(10.0)
    assert trades[0].pnl_usd == pytest.approx(63.0)


def test_replay_signal_parity_detects_missing_live_orders():
    bars = make_bars(days=20, drift=0.02, seed=5)
    spec = REGISTRY["sma_cross"]
    # Provide only one bogus live order -> parity must be low
    fake_live = [(bars.index[5].isoformat(), "buy")]
    par = replay_signal_parity(spec, bars, fake_live, window_start=bars.index[0], window_end=bars.index[-1])
    assert par.replay_signals > 2
    assert par.parity_pct < 50.0
