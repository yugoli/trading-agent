"""Tests for plain-English strategy trigger and execution-level snapshots."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trader.bars import MARKET_TZ
from trader.triggers import describe_trigger


def _orb_bars() -> pd.DataFrame:
    idx = pd.date_range("2026-12-15 09:30", periods=6, freq="5min", tz=MARKET_TZ)
    return pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 101.5, 101.0, 101.2],
            "High": [102.0, 103.5, 103.0, 102.5, 102.0, 102.2],
            "Low": [99.5, 100.5, 101.0, 100.8, 100.5, 100.9],
            "Close": [101.0, 102.0, 101.5, 101.0, 101.2, 101.8],
            "Volume": [1000] * 6,
        },
        index=idx,
    )


def test_orb_watching_before_cutoff():
    bars = _orb_bars()
    snap = describe_trigger("orb", "TSLA", bars, now=pd.Timestamp("2026-12-15 10:15", tz=MARKET_TZ), is_open=False)
    assert snap.state == "Watching"
    assert snap.current_price == 101.8
    assert "$103.50" in snap.detail
    assert "11:30 ET" in snap.detail


def test_orb_done_for_day_after_cutoff():
    bars = _orb_bars()
    snap = describe_trigger("orb", "TSLA", bars, now=pd.Timestamp("2026-12-15 12:30", tz=MARKET_TZ), is_open=False)
    assert snap.state == "Done for day"
    assert "$103.50" in snap.detail


def test_orb_live_shows_stop_and_target():
    bars = _orb_bars()
    snap = describe_trigger(
        "orb", "TSLA", bars, now=pd.Timestamp("2026-12-15 10:30", tz=MARKET_TZ), is_open=True, entry_price=104.0
    )
    assert snap.state == "LIVE"
    assert "$99.50" in snap.detail  # range low stop
    assert "$112.00" in snap.detail  # 104 + 2 * (103.5 - 99.5)


def test_monday_intraday_idle_on_tuesday():
    snap = describe_trigger(
        "monday_intraday", "QQQ", None, now=pd.Timestamp("2026-12-15 12:30", tz=MARKET_TZ), is_open=False
    )
    assert snap.state == "Idle today"
    assert "Mondays only" in snap.detail


def test_turn_of_month_waiting_shows_next_date():
    snap = describe_trigger(
        "turn_of_month", "DIA", None, now=pd.Timestamp("2026-12-15 12:30", tz=MARKET_TZ), is_open=False
    )
    assert snap.state == "Idle today"
    assert "Dec 31" in snap.detail


def test_rsi2_swing_watching_and_paused():
    idx = pd.date_range("2026-01-01", periods=220, freq="B", tz=MARKET_TZ)
    uptrend = np.linspace(100.0, 140.0, 220)
    bars_up = pd.DataFrame(
        {"Open": uptrend, "High": uptrend + 1, "Low": uptrend - 1, "Close": uptrend, "Volume": 1000},
        index=idx,
    )
    snap = describe_trigger("rsi2_swing", "SPY", bars_up, now=idx[-1], is_open=False)
    assert snap.state == "Watching"
    assert "RSI(2) < 10" in snap.detail
    assert "SMA200" in snap.detail

    downtrend = np.linspace(140.0, 100.0, 220)
    bars_dn = pd.DataFrame(
        {"Open": downtrend, "High": downtrend + 1, "Low": downtrend - 1, "Close": downtrend, "Volume": 1000},
        index=idx,
    )
    snap_dn = describe_trigger("rsi2_swing", "SPY", bars_dn, now=idx[-1], is_open=False)
    assert snap_dn.state == "Paused (trend)"
    assert "below SMA200" in snap_dn.detail

    snap_live = describe_trigger("rsi2_swing", "SPY", bars_up, now=idx[-1], is_open=True)
    assert snap_live.state == "LIVE"
    assert "SMA5" in snap_live.detail
