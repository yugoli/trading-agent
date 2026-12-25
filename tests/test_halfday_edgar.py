"""Tests for NYSE half-day early-close handling and CIK-matched EDGAR event extraction."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from scripts.build_events import _extract_8k_events_from_submissions, _source_matches_cik
from trader.bars import MARKET_TZ, completed_bars
from trader.data import _filter_session
from trader.sessions import session_phase
from trader.strategies import (  # noqa: F401
    calendar_effects,
    noise_breakout,
    orb,
    orb_pair,
    vwap_reversion,
)
from trader.strategies._calendar import intraday_flat_time, is_half_day, rth_close_time
from trader.strategy import REGISTRY, target_positions


@pytest.mark.parametrize(
    "date_str,expected",
    [
        ("2024-07-03", True),
        ("2024-11-29", True),
        ("2024-12-24", True),
        ("2025-07-03", True),
        ("2025-11-28", True),
        ("2025-12-24", True),
        ("2026-07-03", False),  # observed July 4 holiday
        ("2026-11-27", True),   # Black Friday
        ("2026-12-24", True),   # Christmas Eve
        ("2026-12-23", False),  # normal weekday
        ("2026-12-25", False),  # Christmas holiday
    ],
)
def test_half_day_calendar_and_close_times(date_str, expected):
    day = pd.Timestamp(date_str)
    assert is_half_day(day) is expected
    assert rth_close_time(day) == (dt.time(13, 0) if expected else dt.time(16, 0))
    assert intraday_flat_time(day, 10) == (dt.time(12, 50) if expected else dt.time(15, 50))
    assert intraday_flat_time(day, 15) == (dt.time(12, 45) if expected else dt.time(15, 45))


def test_session_phase_and_filter_session_clip_half_day_at_1300():
    assert session_phase(pd.Timestamp("2026-12-24 12:55", tz=MARKET_TZ)) == "RTH"
    assert session_phase(pd.Timestamp("2026-12-24 13:00", tz=MARKET_TZ)) == "AFTERHOURS"
    assert session_phase(pd.Timestamp("2026-12-24 15:55", tz=MARKET_TZ)) == "AFTERHOURS"

    idx = pd.to_datetime([
        "2026-12-23 15:55",
        "2026-12-23 16:00",
        "2026-12-24 09:30",
        "2026-12-24 12:55",
        "2026-12-24 13:05",
        "2026-12-24 15:55",
    ]).tz_localize(MARKET_TZ)
    bars = pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5, "Volume": 1000.0}, index=idx)
    filtered = _filter_session(bars, timeframe="5m", session="rth")
    kept = [ts.strftime("%Y-%m-%d %H:%M") for ts in filtered.index]
    assert kept == ["2026-12-23 15:55", "2026-12-24 09:30", "2026-12-24 12:55"]


def test_completed_bars_1d_respects_half_day_close():
    # On 2026-12-24 (half day), 12:54 bar completes the daily bar
    half_idx = pd.date_range("2026-12-24 09:30", "2026-12-24 12:54", freq="1min", tz=MARKET_TZ)
    half_1m = pd.DataFrame({"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.5, "Volume": 100.0}, index=half_idx)
    assert len(completed_bars(half_1m, "1d")) == 1

    # One minute earlier (12:53) is still incomplete
    assert len(completed_bars(half_1m.iloc[:-1], "1d")) == 0

    # On a normal day (2026-12-23), 12:54 is NOT complete; requires 15:54
    full_idx = pd.date_range("2026-12-23 09:30", "2026-12-23 12:54", freq="1min", tz=MARKET_TZ)
    full_1m = pd.DataFrame({"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.5, "Volume": 100.0}, index=full_idx)
    assert len(completed_bars(full_1m, "1d")) == 0


@pytest.mark.parametrize("name", ["orb", "orb_pair", "noise_breakout", "vwap_reversion"])
def test_intraday_strategies_flatten_before_half_day_close(name):
    # Steady uptrend through 2026-12-24 09:30..12:55 ET triggers entries on breakout strategies
    idx = pd.date_range("2026-12-24 09:30", "2026-12-24 12:55", freq="5min", tz=MARKET_TZ)
    prices = [100.0 + i * 0.5 for i in range(len(idx))]
    bars = pd.DataFrame(
        {
            "Open": prices,
            "High": [p + 0.3 for p in prices],
            "Low": [p - 0.1 for p in prices],
            "Close": [p + 0.2 for p in prices],
            "Volume": 10_000.0,
        },
        index=idx,
    )
    out = target_positions(REGISTRY[name], bars)
    assert out.iloc[-1] == 0.0  # 12:55 bar must be flat


def test_edgar_submissions_and_cik_match_helpers():
    payload = {
        "filings": {
            "recent": {
                "form": ["8-K", "8-K", "10-Q", "8-K", "8-K"],
                "filingDate": ["2026-12-01", "2026-12-05", "2026-12-06", "2026-12-10", "2020-01-01"],
                "items": [["2.02", "9.01"], ["1.02", "9.01"], ["1.01"], ["5.02"], ["1.01"]],
            }
        }
    }
    rows = _extract_8k_events_from_submissions("TSLA", payload, start="2023-01-01", end="2026-12-25")
    assert len(rows) == 2
    assert rows[0]["date"] == "2026-12-05" and "1.02" in rows[0]["label"]
    assert rows[1]["date"] == "2026-12-10" and "5.02" in rows[1]["label"]

    assert _source_matches_cik({"ciks": ["0001318605"]}, "0001318605") is True
    assert _source_matches_cik({"ciks": ["1318605", "0000999999"]}, "0001318605") is True
    assert _source_matches_cik({"ciks": ["0000320193"]}, "0001318605") is False
    assert _source_matches_cik({}, "0001318605") is False
