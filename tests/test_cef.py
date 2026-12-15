"""Tests for CEF discount-to-NAV data pipeline, scanner, and mean-reversion strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trader import strategies  # noqa: F401
from trader.cef import (
    compute_discount_frame,
    load_all_discounts,
    nav_ticker,
    render_cef_scan,
    scan_cef_discounts,
)
from trader.strategy import REGISTRY, target_positions


def test_compute_discount_frame_and_glitch_filter():
    idx = pd.bdate_range("2025-01-02", periods=5)
    prices = pd.DataFrame(
        {
            "USA": [9.0, 9.5, 10.0, 100.0, 9.2],  # day 4 is a glitch tick (+900% premium)
            "XUSAX": [10.0, 10.0, 10.0, 10.0, 10.0],
        },
        index=idx,
    )
    assert nav_ticker("usa") == "XUSAX"
    df = compute_discount_frame(prices, symbols=("USA",))
    assert len(df) == 4  # glitch day dropped
    assert df.iloc[0]["discount"] == pytest.approx(-0.10)
    assert df.iloc[2]["discount"] == pytest.approx(0.0)


def test_scan_cef_discounts_ranks_and_classifies(tmp_path):
    idx = pd.bdate_range("2025-01-02", periods=260)
    rng = np.random.default_rng(1)
    rows = []
    # Fund A: normal around -5%, crashes to -14% on last day -> BUY
    disc_a = list(rng.normal(-0.05, 0.015, size=259)) + [-0.14]
    # Fund B: normal around +10% premium, drops to +3% premium (z < -2, but NOT a discount) -> NEUTRAL
    disc_b = list(rng.normal(0.10, 0.015, size=259)) + [0.03]
    for day, da, db in zip(idx, disc_a, disc_b):
        rows.append({"date": day.date().isoformat(), "symbol": "FUNDA", "price": 10.0, "nav": 10.0, "discount": da})
        rows.append({"date": day.date().isoformat(), "symbol": "FUNDB", "price": 10.0, "nav": 10.0, "discount": db})
    csv_path = tmp_path / "cef_discounts.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    load_all_discounts.cache_clear()

    scanned = scan_cef_discounts(csv_path)
    by_sym = {r.symbol: r for r in scanned}
    assert by_sym["FUNDA"].signal == "BUY" and by_sym["FUNDA"].zscore < -2.0
    assert by_sym["FUNDB"].signal == "NEUTRAL"  # premium fund blocked by discount < -2% rule
    assert "FUNDA" in render_cef_scan(scanned)


def test_cef_discount_strategy_entries_mean_exit_and_time_stop():
    idx = pd.bdate_range("2024-01-02", periods=360, tz="America/New_York")
    rng = np.random.default_rng(7)
    # 260 days normal around -6% (+/- 1%)
    disc = list(rng.normal(-0.06, 0.01, size=260))
    # Trade 1: sharp discount blowout to -12% for 5 days, then snaps back to -5% (z >= 0) -> exits on reversion
    disc += [-0.12] * 5 + [-0.05] * 10
    # Trade 2: persistent blowout to -13% for 70 days -> must exit at 60-session time stop
    disc += [-0.13] * 85
    df = pd.DataFrame(
        {"Open": 10.0, "High": 10.1, "Low": 9.9, "Close": 10.0, "Volume": 500_000, "Discount": disc},
        index=idx,
    )
    out = target_positions(REGISTRY["cef_discount"], df)
    # Trade 1 entered at bar 260 and exited once discount reverted to -5%
    assert out.iloc[260] == 1.0
    assert out.iloc[266] == 0.0
    # Trade 2 entered at bar 275 and exited after 60 sessions (bar 275 + 60 = 335)
    assert out.iloc[275] == 1.0
    assert out.iloc[275 + 59] == 1.0
    assert out.iloc[275 + 60] == 0.0


def test_cef_discount_ignores_premium_funds():
    idx = pd.bdate_range("2024-01-02", periods=280, tz="America/New_York")
    rng = np.random.default_rng(2)
    # Trades at +12% premium, drops to +2% premium (z < -2, still above -2% discount cap)
    disc = list(rng.normal(0.12, 0.01, size=260)) + [0.02] * 20
    df = pd.DataFrame(
        {"Open": 10.0, "High": 10.1, "Low": 9.9, "Close": 10.0, "Volume": 500_000, "Discount": disc},
        index=idx,
    )
    out = target_positions(REGISTRY["cef_discount"], df)
    assert (out == 0.0).all()
