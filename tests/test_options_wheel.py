"""Tests for small-cap/BDC VRP options wheel backtester, scanner helpers, planner, and ledger."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from trader.options_wheel import (
    LiveWheelQuote,
    WheelError,
    WheelLedger,
    WheelScanRow,
    backtest_wheel,
    next_monthly_expiry,
    plan_wheel_put,
    render_live_wheel_quote,
    render_wheel_backtest,
    render_wheel_backtest_table,
    render_wheel_ledger,
    render_wheel_scan,
    strike_step,
    synthetic_strikes,
)


def test_strike_grid_and_next_monthly_expiry():
    assert strike_step(20.0) == 0.5
    assert strike_step(35.0) == 1.0
    assert strike_step(80.0) == 2.5
    assert strike_step(150.0) == 5.0
    strikes = synthetic_strikes(20.0)
    assert min(strikes) <= 14.0 and max(strikes) >= 26.0

    # Dec 25, 2026 -> Jan 15, 2027 is 21 DTE (<25), so skips to Feb 19, 2027 (56 DTE) or matches window
    exp = next_monthly_expiry(dt.date(2026, 12, 25), min_dte=25, max_dte=45)
    assert (exp - dt.date(2026, 12, 25)).days >= 25
    # Dec 1, 2026 -> Jan 15, 2027 is 45 DTE (in [25, 45])
    assert next_monthly_expiry(dt.date(2026, 12, 1), min_dte=25, max_dte=45) == dt.date(2027, 1, 15)


def test_plan_wheel_put_gates():
    strikes = synthetic_strikes(20.0)
    ok = plan_wheel_put("ARCC", "2027-02-19", spot=20.0, iv=0.25, rv_20d=0.18, dte_days=35, strikes=strikes)
    assert ok.vol_ok is True and not ok.skip_reasons
    assert ok.strike < 20.0 and ok.collateral_usd == pytest.approx(ok.strike * 100.0)
    assert ok.model_credit > 0 and ok.ann_yield_pct > 0

    blocked = plan_wheel_put(
        "HIGH",
        "2027-02-19",
        spot=55.0,
        iv=0.20,
        rv_20d=0.25,
        dte_days=35,
        strikes=synthetic_strikes(55.0),
        vix_3m_ratio=1.08,
        earnings_in_window=True,
    )
    assert blocked.vol_ok is False
    assert len(blocked.skip_reasons) == 4


def test_backtest_wheel_calm_range_and_filters():
    idx = pd.bdate_range("2024-01-02", periods=220)
    rng = np.random.default_rng(7)
    # Calm oscillating $20 stock with explicit IV > RV
    rets = rng.normal(0.0002, 0.008, size=len(idx))
    closes = pd.Series(20.0 * np.cumprod(1.0 + rets), index=idx)
    iv = pd.Series(0.30, index=idx)

    res = backtest_wheel(closes, symbol="ARCC", iv_series=iv, target_dte=35, take_profit_frac=0.50)
    assert res.csp_cycles >= 3
    assert res.total_premium_usd > 0
    assert res.early_tp_closes >= 1
    assert res.win_rate_pct > 50.0
    assert "ARCC" in render_wheel_backtest(res)
    assert "ARCC" in render_wheel_backtest_table([res])

    # Earnings skip test
    earn = {idx[i].date() for i in range(30, 180, 20)}
    res_earn = backtest_wheel(closes, symbol="ARCC", iv_series=iv, earnings_dates=earn)
    assert res_earn.skipped_earnings > 0

    # VIX/VIX3M backwardation skip test
    ratio = pd.Series(1.15, index=idx)
    res_back = backtest_wheel(closes, symbol="ARCC", iv_series=iv, vix_3m_ratio=ratio)
    assert res_back.csp_cycles == 0 and res_back.skipped_vol > 0


def test_backtest_wheel_assignment_and_covered_call_cycle():
    # Flat 40d -> sharp drop forcing assignment -> recovery triggering covered call & call-away
    idx = pd.bdate_range("2024-01-02", periods=200)
    vals = (
        [20.0] * 40
        + [20.0 - i * 0.25 for i in range(1, 25)]   # falls to 14.0 -> CSP assigned
        + [14.0 + i * 0.15 for i in range(1, 60)]   # climbs back to 23.0 -> CC called away
        + [23.0] * 77
    )
    closes = pd.Series(vals, index=idx)
    iv = pd.Series(0.35, index=idx)
    res = backtest_wheel(closes, symbol="TEST", iv_series=iv, target_dte=30, take_profit_frac=0.95, close_dte=0)
    assert res.assignments >= 1
    assert res.cc_cycles >= 1
    assert res.wheel_max_dd_pct < 0.0  # daily MTM captures unrealized drawdown while holding assigned shares


def test_backtest_wheel_short_series_raises():
    idx = pd.bdate_range("2025-01-02", periods=20)
    with pytest.raises(WheelError):
        backtest_wheel(pd.Series(20.0, index=idx))


def test_wheel_ledger_and_renderers(tmp_path):
    p = plan_wheel_put("ARCC", "2027-02-19", spot=20.0, iv=0.26, rv_20d=0.18, dte_days=35, strikes=synthetic_strikes(20.0))
    q = LiveWheelQuote(
        plan=p,
        occ_symbol="ARCC270219P00019000",
        bid=0.35,
        ask=0.40,
        mid=0.375,
        spread_pct=13.3,
        model_minus_mid=round(p.model_credit - 0.375, 3),
    )
    ledger = WheelLedger(tmp_path / "wheel_ledger.jsonl")
    ledger.append(q, mode="shadow")
    recs = ledger.records()
    assert len(recs) == 1
    assert "ARCC" in render_live_wheel_quote(q)
    assert "ARCC" in render_wheel_ledger(recs)

    scan_row = WheelScanRow(
        symbol="ARCC", spot=20.0, expiry="2027-02-19", dte=35, strike=19.0, collateral_usd=1900.0,
        delta=0.24, bid=0.35, ask=0.38, mid=0.365, spread_pct=8.2, oi=500, volume=40,
        iv_pct=26.0, rv20_pct=18.0, vrp_pts=8.0, ann_yield_pct=20.0, earnings_in_window=False,
        passed=False, fail_reasons=("spread 8.2%>8%",),
    )
    rendered = render_wheel_scan([scan_row], ["XYZ: no chain"])
    assert "ARCC" in rendered and "spread 8.2%>8%" in rendered and "XYZ: no chain" in rendered
