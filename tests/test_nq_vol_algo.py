"""Unit tests for the NQ intraday volatility / unusual-move strategy engine."""

from __future__ import annotations

import datetime as dt

import numpy as np

from scripts.nq_vol_algo.engine import (
    SessionDay,
    StrategyConfig,
    compute_day_signals,
    precompute_yardsticks,
    run_backtest,
)


def _make_flat_session(d: dt.date, base: float = 100.0, drift: float = 0.0) -> SessionDay:
    t = np.arange(390, dtype=np.float64)
    c = base + drift * (t / 389.0)
    o = np.concatenate(([base], c[:-1]))
    h = np.maximum(o, c) + 0.05
    l = np.minimum(o, c) - 0.05
    v = np.full(390, 1000.0)
    return SessionDay(
        date=d,
        open_arr=o,
        high_arr=h,
        low_arr=l,
        close_arr=c,
        vol_arr=v,
        vwap_arr=c.copy(),
        traded_minutes=390,
        day_open=float(o[0]),
        day_close=float(c[-1]),
        day_high=float(np.max(h)),
        day_low=float(np.min(l)),
        is_full_session=True,
    )


def test_past_symmetry_and_zero_inside_usual_move() -> None:
    d0 = dt.date(2025, 1, 2)
    sessions = []
    cur = d0
    for i in range(15):
        while cur.weekday() >= 5:
            cur += dt.timedelta(days=1)
        sessions.append(_make_flat_session(cur, base=100.0, drift=1.0 if i % 2 == 0 else -1.0))
        cur += dt.timedelta(days=1)

    yard = precompute_yardsticks(sessions)
    cfg = StrategyConfig(symbol="QQQ", look_convention="clock_end")

    # Test symmetric +2x and -2x move beyond usual_move
    s_up = _make_flat_session(sessions[14].date, base=100.0, drift=0.0)
    s_dn = _make_flat_session(sessions[14].date, base=100.0, drift=0.0)
    um = yard[14]["usual_move_pts"]
    s_up.close_arr[50] = 100.0 + 2.0 * um[50]
    s_dn.close_arr[50] = 100.0 - 2.0 * um[50]
    s_up.close_arr[60] = 100.0 + 0.5 * um[60]  # inside usual move -> Past = 0

    past_up, *_ = compute_day_signals(s_up, yard[14], cfg)
    past_dn, *_ = compute_day_signals(s_dn, yard[14], cfg)

    assert np.isclose(past_up[50], 1.0 / cfg.past_div)
    assert np.isclose(past_dn[50], -1.0 / cfg.past_div)
    assert past_up[60] == 0.0


def test_stop_loss_fill_uses_open_if_worse() -> None:
    d0 = dt.date(2025, 1, 2)
    sessions = []
    cur = d0
    for i in range(15):
        while cur.weekday() >= 5:
            cur += dt.timedelta(days=1)
        sessions.append(_make_flat_session(cur, base=100.0, drift=1.0))
        cur += dt.timedelta(days=1)

    # Make day 14 rally smoothly -> enter long at 09:45 open (idx 15), then gap-crash on idx 16
    s = sessions[14]
    s.close_arr[:15] = np.linspace(100.0, 100.45, 15)
    s.open_arr[15] = 100.45
    s.high_arr[15] = 100.50
    s.low_arr[15] = 100.40
    s.close_arr[15] = 100.45
    # Massive adverse gap open on idx 16 well below stop
    s.open_arr[16] = 95.0
    s.high_arr[16] = 95.1
    s.low_arr[16] = 94.9
    s.close_arr[16] = 95.0

    yard = precompute_yardsticks(sessions)
    cfg = StrategyConfig(symbol="QQQ", look_convention="clock_end", cost_bps_rt=0.0)
    trades, _ = run_backtest(sessions, yard, cfg)
    assert len(trades) >= 1
    t0 = trades[0]
    assert t0.exit_reason == "stop"
    assert t0.exit_price == 95.0  # filled at worse open, not theoretical stop price
    assert t0.net_pnl < -500.0
