"""Tests for weekly QQQ iron condor pricing, vol filter, backtest, MLEG builder, and ledger."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from trader.options_condor import (
    CondorError,
    LiveCondorQuote,
    OptionsLedger,
    backtest_weekly_condor,
    build_mleg_condor_order,
    call_delta,
    call_price,
    next_weekly_friday,
    plan_condor,
    put_delta,
    put_price,
    realized_vol,
    render_backtest,
    render_ledger,
    render_live_quote,
    size_contracts,
    smile_vol,
    vol_filter_ok,
)


def test_bs_parity_and_deltas():
    spot, strike, t, vol, rate = 500.0, 500.0, 7 / 365.0, 0.22, 0.04
    c = call_price(spot, strike, t, vol, rate)
    p = put_price(spot, strike, t, vol, rate)
    # Put-call parity: C - P = S - K * exp(-rT)
    assert c - p == pytest.approx(spot - strike * np.exp(-rate * t), abs=1e-6)
    assert 0.45 < call_delta(spot, strike, t, vol, rate) < 0.55
    assert -0.55 < put_delta(spot, strike, t, vol, rate) < -0.45
    # Put skew raises OTM put vol; call skew lowers OTM call vol (floored at 0.6x ATM)
    assert smile_vol(0.20, 500.0, 480.0) > 0.20
    assert smile_vol(0.20, 500.0, 520.0) < 0.20


def test_vol_filter_and_next_weekly_friday():
    assert vol_filter_ok(0.18, 0.22) is True
    assert vol_filter_ok(0.18, 0.22, vix_3m_ratio=0.90) is True
    assert vol_filter_ok(0.18, 0.22, vix_3m_ratio=1.05) is False
    assert vol_filter_ok(0.25, 0.22) is False
    assert vol_filter_ok(None, 0.22) is False
    # Monday Dec 7, 2026 -> Friday Dec 11 (4 DTE >= 4)
    assert next_weekly_friday(dt.date(2026, 12, 7), min_dte=4) == dt.date(2026, 12, 11)
    # Wednesday Dec 9, 2026 -> skips Dec 11 (2 DTE < 4) -> Dec 18
    assert next_weekly_friday(dt.date(2026, 12, 9), min_dte=4) == dt.date(2026, 12, 18)


@pytest.mark.parametrize(
    ("today", "expected"),
    [
        (dt.date(2026, 12, 18), dt.date(2026, 12, 24)),  # Christmas Friday -> Thursday
        (dt.date(2026, 12, 24), dt.date(2026, 12, 31)),  # New Year's Friday -> Thursday
        (dt.date(2026, 3, 27), dt.date(2026, 4, 2)),  # Good Friday -> Thursday
        (dt.date(2026, 12, 21), dt.date(2026, 12, 31)),  # Dec 24 is 3 DTE (< 4) -> next week
    ],
)
def test_next_weekly_friday_moves_back_from_market_holiday(today, expected):
    assert next_weekly_friday(today, min_dte=4) == expected


def test_condor_shadow_run_skips_when_market_closed(monkeypatch, capsys):
    from trader import cli, live
    from trader.strategies import _calendar

    def _fail():
        raise AssertionError("must not reach Alpaca when the market is closed")

    monkeypatch.setattr(_calendar, "is_trading_day", lambda day: False)
    monkeypatch.setattr(live, "_require_keys", _fail)
    monkeypatch.setattr("sys.argv", ["trader", "condor", "plan", "--log-shadow"])
    assert cli.main() == 0
    assert "market closed" in capsys.readouterr().out


def test_plan_condor_sizing_and_mleg_order():
    strikes = [float(k) for k in range(440, 560)]
    p = plan_condor("QQQ", "2026-12-18", spot=500.0, vxn=0.22, rv_20d=0.18, dte_days=7, strikes=strikes, width=10.0)
    assert p.vol_ok is True
    assert p.lp < p.sp < 500.0 < p.sc < p.lc
    assert p.sp - p.lp == 10.0 and p.lc - p.sc == 10.0
    assert 0.15 <= p.put_delta <= 0.25
    assert 0.06 <= p.call_delta <= 0.15
    assert p.model_credit > 0 and p.max_loss_usd > 0
    assert size_contracts(10_000.0, p) == 1

    req = build_mleg_condor_order("QQQ261218P00475000", "QQQ261218P00485000", "QQQ261218C00520000", "QQQ261218C00530000", 1, p.model_credit)
    assert len(req.legs) == 4 and req.limit_price < 0

    with pytest.raises(CondorError):
        build_mleg_condor_order("A", "B", "C", "D", 0, 1.0)


def test_backtest_weekly_condor_synthetic_range_market():
    idx = pd.bdate_range("2025-01-02", periods=160)
    rng = np.random.default_rng(7)
    # Calm oscillating underlying (realized vol ~12%) with VXN at 22% -> spreads should profit
    rets = rng.normal(0.0002, 0.007, size=160)
    closes = pd.Series(500.0 * np.cumprod(1.0 + rets), index=idx)
    vxn = pd.Series(22.0, index=idx)
    res = backtest_weekly_condor(closes, vxn, sleeve_usd=10_000.0, width=10.0)
    assert res.weeks_traded > 10
    assert res.total_pnl_usd > 0 and res.win_rate_pct > 50.0
    assert "Modeled Weekly Iron Condor" in render_backtest(res)

    # Term-structure backwardation filter skips weeks where VIX/VIX3M > 1.0
    ratio = pd.Series(np.where(np.arange(160) % 20 < 10, 0.90, 1.08), index=idx)
    res_filtered = backtest_weekly_condor(closes, vxn, sleeve_usd=10_000.0, width=10.0, vix_3m_ratio=ratio)
    assert res_filtered.weeks_skipped > res.weeks_skipped
    assert res_filtered.weeks_traded < res.weeks_traded


def test_options_ledger_round_trip(tmp_path):
    strikes = [float(k) for k in range(440, 560)]
    p = plan_condor(
        "QQQ", "2026-12-18", 500.0, 0.22, 0.18, 7, strikes,
        vix_3m_ratio=0.91, term_shape="full_contango", skew_25d_pts=5.2,
    )
    q = LiveCondorQuote(
        plan=p,
        occ_lp="QQQ261218P00475000",
        occ_sp="QQQ261218P00485000",
        occ_sc="QQQ261218C00520000",
        occ_lc="QQQ261218C00530000",
        broker_mid_credit=round(p.model_credit - 0.10, 3),
        broker_nat_credit=round(p.model_credit - 0.20, 3),
        model_minus_mid=0.10,
        leg_quotes={},
        positioning={
            "skew_25d_pts": 5.2,
            "put25_iv_pct": 25.0,
            "call25_iv_pct": 19.8,
            "implied_put_skew_per_pct": 1.1,
            "implied_call_skew_per_pct": 0.45,
            "pc_oi": 1.35,
            "top_oi_strikes": [{"strike": 490.0, "total_oi": 25000}],
        },
    )
    rendered = render_live_quote(q)
    assert "Weekly Iron Condor Plan" in rendered
    assert "VIX/3M 0.910 (full_contango)" in rendered
    assert "25d skew +5.2 pts" in rendered and "Top OI pins: 490" in rendered
    ledger = OptionsLedger(tmp_path / "options_ledger.jsonl")
    ledger.append(q, mode="shadow")
    recs = ledger.records()
    assert len(recs) == 1 and recs[0]["model_minus_mid"] == pytest.approx(0.10)
    assert recs[0]["positioning"]["skew_25d_pts"] == pytest.approx(5.2)
    assert "Model - Mid gap" in render_ledger(recs)
    assert realized_vol([100.0] * 25, window=20) == pytest.approx(0.0)
