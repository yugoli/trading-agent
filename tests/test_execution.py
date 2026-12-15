"""Tests for RTH collared limit order routing and NBBO bid-ask spread gate."""

from __future__ import annotations

import pytest

from trader import strategies  # noqa: F401
from trader.live import (
    build_rth_limit_params,
    check_spread_gate,
    compute_quote_snapshot,
)
from trader.strategy import REGISTRY


def test_compute_quote_snapshot_and_spread_gate():
    q_tight = compute_quote_snapshot(19.99, 20.01)  # 10 bps spread
    assert q_tight is not None
    assert q_tight.mid == pytest.approx(20.0)
    assert q_tight.spread_bps == pytest.approx(10.0)

    ok, _ = check_spread_gate("buy", q_tight, max_spread_bps=25.0)
    assert ok is True

    q_wide = compute_quote_snapshot(19.90, 20.10)  # 100 bps spread
    assert q_wide is not None and q_wide.spread_bps == pytest.approx(100.0)
    ok_buy, reason = check_spread_gate("buy", q_wide, max_spread_bps=25.0)
    assert ok_buy is False and "100.0 bps" in reason

    # Exits are NEVER blocked even on a wide spread or missing quote
    assert check_spread_gate("sell", q_wide, max_spread_bps=25.0)[0] is True
    assert check_spread_gate("sell", None, max_spread_bps=25.0)[0] is True

    # Missing quote fails closed on entries when spread gate is active
    ok_missing, reason_m = check_spread_gate("buy", None, max_spread_bps=25.0)
    assert ok_missing is False and "missing NBBO" in reason_m

    # Invalid / crossed quotes return None
    assert compute_quote_snapshot(0.0, 10.0) is None
    assert compute_quote_snapshot(10.05, 10.00) is None


def test_build_rth_limit_params_uses_mid_with_collar():
    q = compute_quote_snapshot(19.99, 20.01)  # mid 20.00
    qty_b, px_b = build_rth_limit_params("buy", notional_usd=500.0, quote=q, ref_price=19.50, collar_bps=10.0)
    # 20.00 * 1.001 = 20.02; floor(500 / 20.02) = 24 whole shares
    assert px_b == pytest.approx(20.02)
    assert qty_b == 24.0

    qty_s, px_s = build_rth_limit_params("sell", notional_usd=500.0, quote=q, ref_price=19.50, position_qty=24.0, collar_bps=10.0)
    assert px_s == pytest.approx(19.98)
    assert qty_s == 24.0

    # Falls back to ref_price when quote is None (25.0 * 1.001 = 25.025 -> banker's round 25.02)
    qty_fb, px_fb = build_rth_limit_params("buy", notional_usd=200.0, quote=None, ref_price=25.0, collar_bps=10.0)
    assert px_fb == pytest.approx(25.02)
    assert qty_fb == 7.0


def test_cef_discount_registered_with_limit_and_spread_gate():
    spec = REGISTRY["cef_discount"]
    assert spec.limit_order is True
    assert spec.max_spread_bps == pytest.approx(25.0)
