"""Tests for US equity 23/5 session schedule, extended-hours limit collars, and feed selection."""

from __future__ import annotations

import pandas as pd
import pytest

from trader.data import _resolve_alpaca_feed
from trader.live import build_extended_limit_params
from trader.sessions import in_session, is_rth, seconds_until_active, seconds_until_pause, session_phase

TZ = "America/New_York"


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=TZ)


@pytest.mark.parametrize(
    "when,expected",
    [
        ("2026-12-06 20:30", "WEEKEND_OR_HOLIDAY"),  # Sunday before 21:00 ET launch
        ("2026-12-06 21:00", "OVERNIGHT"),  # Sunday 21:00 ET 23/5 launch!
        ("2026-12-07 02:30", "OVERNIGHT"),  # Monday 2:30 AM ET overnight
        ("2026-12-07 04:00", "PREMARKET"),  # Monday pre-market open
        ("2026-12-07 09:30", "RTH"),  # Regular Trading Hours
        ("2026-12-07 16:00", "AFTERHOURS"),  # After-hours
        ("2026-12-07 20:00", "MAINTENANCE"),  # Daily 8-9 PM ET maintenance pause
        ("2026-12-07 20:59", "MAINTENANCE"),
        ("2026-12-07 21:00", "OVERNIGHT"),  # Re-opens for Tuesday's trade date
        ("2026-12-11 20:00", "WEEKEND_OR_HOLIDAY"),  # Friday close -> weekend
        ("2026-12-12 12:00", "WEEKEND_OR_HOLIDAY"),  # Saturday
        ("2026-12-24 21:00", "WEEKEND_OR_HOLIDAY"),  # Night before Christmas holiday
        ("2026-12-25 10:00", "WEEKEND_OR_HOLIDAY"),  # Christmas Day
    ],
)
def test_session_phase_23x5_schedule(when, expected):
    assert session_phase(ts(when)) == expected


def test_in_session_isolates_rth_from_overnight():
    sun_night = ts("2026-12-06 21:15")
    assert in_session(sun_night, "23x5") is True
    assert in_session(sun_night, "extended") is False
    assert in_session(sun_night, "rth") is False
    assert is_rth(sun_night) is False

    mon_rth = ts("2026-12-07 10:00")
    assert in_session(mon_rth, "rth") is True
    assert in_session(mon_rth, "extended") is True
    assert in_session(mon_rth, "23x5") is True

    maint = ts("2026-12-07 20:30")
    assert in_session(maint, "23x5") is False


def test_seconds_until_active_and_pause_for_23x5():
    # Sunday 20:30 ET -> 25 min until 20:55 ET pre-open buffer for 23/5
    assert seconds_until_active(ts("2026-12-06 20:30"), ("23x5",), buffer_min=5) == pytest.approx(25 * 60)
    # Sunday 21:05 ET -> active now (0s), next pause is Monday 20:05 ET (23 hours)
    assert seconds_until_active(ts("2026-12-06 21:05"), ("23x5",), buffer_min=5) == 0.0
    assert seconds_until_pause(ts("2026-12-06 21:05"), ("23x5",), buffer_min=5) == pytest.approx(23 * 3600)
    # Monday 20:15 ET during maintenance -> 40 min until 20:55 ET reopen
    assert seconds_until_active(ts("2026-12-07 20:15"), ("23x5",), buffer_min=5) == pytest.approx(40 * 60)
    # Mixed book (rth + 23x5) wakes up for Sunday 21:00 ET
    assert seconds_until_active(ts("2026-12-06 20:30"), ("rth", "23x5"), buffer_min=5) == pytest.approx(25 * 60)


def test_build_extended_limit_params_collars_price_and_uses_whole_shares():
    qty, px = build_extended_limit_params("buy", notional_usd=500.0, ref_price=200.0, collar_bps=30.0)
    assert qty == 2.0
    assert px == pytest.approx(200.60)

    qty_s, px_s = build_extended_limit_params("sell", notional_usd=400.0, ref_price=200.0, position_qty=2.0, collar_bps=30.0)
    assert qty_s == 2.0
    assert px_s == pytest.approx(199.40)

    with pytest.raises(ValueError, match="too small"):
        build_extended_limit_params("buy", notional_usd=100.0, ref_price=250.0)


def test_resolve_alpaca_feed_selects_overnight_for_23x5(monkeypatch):
    from alpaca.data.enums import DataFeed

    monkeypatch.delenv("ALPACA_DATA_FEED", raising=False)
    assert _resolve_alpaca_feed("auto", "rth") == DataFeed.IEX
    assert _resolve_alpaca_feed("auto", "23x5") == DataFeed.OVERNIGHT
    assert _resolve_alpaca_feed("boats", "23x5") == DataFeed.BOATS
    assert _resolve_alpaca_feed("delayed_sip", "rth") == DataFeed.DELAYED_SIP
    monkeypatch.setenv("ALPACA_DATA_FEED", "sip")
    assert _resolve_alpaca_feed("auto", "23x5") == DataFeed.SIP
