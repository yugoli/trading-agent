"""Tests for the tactical catalyst sleeve, headline classifier, expanded universes, and pair deployments."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import replace
from unittest.mock import patch

import pandas as pd
import pytest

from trader.bars import MARKET_TZ
from trader.catalysts import (
    MAX_TACTICAL_SIZE,
    Catalyst,
    CatalystError,
    ScannedCatalyst,
    add_catalyst,
    classify_headline,
    evaluate_catalyst,
    expire_catalysts,
    load_catalysts,
    render_scan_markdown,
    save_catalysts,
    set_catalyst_status,
    suggest_instrument,
)
from trader.dashboard import build_snapshot, dispatch
from trader.deploy import Deployment, DeployError, add_deployment, load_deployments, remove_deployment, save_deployments
from trader.events import Calendar, Event
from trader.report import UNIVERSES, resolve_symbols

SAMPLE = Catalyst(
    id="2026-12-07-cat-a",
    created="2026-12-07",
    symbol="TSLA",
    instrument="TSLQ",
    direction="short_via_inverse",
    archetype="deal_break",
    headline="Tesla and SpaceX merger talks fail",
    source="https://example.com/tsla-spacex",
    thesis="Merger premium unwinds as speculative longs exit; breaks if talks resume.",
    entry_rule="Buy TSLQ on first 15m close below TSLA opening-range low.",
    stop_pct=5.0,
    target_pct=12.0,
    expires="2026-12-11",
    size=0.10,
)


@pytest.mark.parametrize(
    "headline,expected",
    [
        ("Tesla and SpaceX merger talks fail after valuation dispute", ("deal_break", "short_via_inverse")),
        ("FTC blocks merger between Acme and Beta Corp", ("deal_break", "short_via_inverse")),
        ("BigTech agrees to acquire CloudCo for $18B", ("ma_announcement", "long")),
        ("Activist takes 7.2% stake in RetailCo, pushes for sale", ("activist_13d", "long")),
        ("SpaceX 180-day lockup expiry unlocks 400M shares", ("lockup_expiry", "short_via_inverse")),
        ("PharmaCo receives FDA approves breakthrough therapy", ("regulatory_shock", "long")),
        ("DOJ sues MegaPlatform over antitrust violations", ("regulatory_shock", "short_via_inverse")),
        ("ChipCo cuts guidance for Q4 revenue", ("earnings_shock", "short_via_inverse")),
        ("CloudCo raises guidance after strong enterprise demand", ("earnings_shock", "long")),
        ("Quiet market session with no corporate news", None),
    ],
)
def test_classify_headline(headline, expected):
    assert classify_headline(headline) == expected


def test_suggest_instrument_maps_bearish_to_inverse_proxy():
    assert suggest_instrument("tsla", "short_via_inverse") == "TSLQ"
    assert suggest_instrument("QQQ", "short_via_inverse") == "PSQ"
    assert suggest_instrument("TSLA", "long") == "TSLA"
    assert suggest_instrument("UNKNOWN", "short_via_inverse") == "UNKNOWN"


def test_catalyst_round_trip_and_state_machine(tmp_path):
    path = tmp_path / "catalysts.json"
    assert load_catalysts(path) == ()
    items = add_catalyst((), SAMPLE)
    save_catalysts(path, items)
    assert load_catalysts(path) == (SAMPLE,)

    # Duplicate id rejected
    with pytest.raises(CatalystError, match="already exists"):
        add_catalyst(items, SAMPLE)

    # Valid lifecycle: proposed -> approved -> active -> closed
    approved = set_catalyst_status(items, SAMPLE.id, "approved", "owner ok")
    assert approved[0].status == "approved"
    active = set_catalyst_status(approved, SAMPLE.id, "active")
    closed = set_catalyst_status(active, SAMPLE.id, "closed", "hit target")
    assert closed[0].status == "closed"

    # Terminal status cannot transition
    with pytest.raises(CatalystError, match="allowed transitions"):
        set_catalyst_status(closed, SAMPLE.id, "approved")


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"size": MAX_TACTICAL_SIZE + 0.05}, "tactical size"),
        ({"size": 0.0}, "tactical size"),
        ({"stop_pct": 0.0}, "stop_pct"),
        ({"stop_pct": 30.0}, "stop_pct"),
        ({"target_pct": -1.0}, "target_pct"),
        ({"expires": "2026-12-01"}, "before created"),
        ({"archetype": "vibes"}, "archetype"),
        ({"direction": "short"}, "direction"),
    ],
)
def test_catalyst_validation_rejects_bad_risk_params(changes, match):
    with pytest.raises(CatalystError, match=match):
        add_catalyst((), replace(SAMPLE, **changes))


def test_expire_catalysts_marks_stale_entries():
    items = add_catalyst((), SAMPLE)
    still_open, expired_none = expire_catalysts(items, dt.date(2026, 12, 11))
    assert expired_none == [] and still_open[0].status == "proposed"

    updated, expired_ids = expire_catalysts(items, dt.date(2026, 12, 12))
    assert expired_ids == [SAMPLE.id] and updated[0].status == "expired"


def test_render_scan_markdown_includes_proxy_and_warnings():
    hit = ScannedCatalyst(
        "alpaca_news",
        "2026-12-07T14:00:00Z",
        ("TSLA",),
        "deal_break",
        "short_via_inverse",
        "Tesla-SpaceX merger talks fail",
        "https://example.com/news",
        "summary",
    )
    md = render_scan_markdown([hit], ["kalshi: timeout"], "2026-12-07")
    assert "TSLA->TSLQ" in md
    assert "deal_break" in md
    assert "kalshi: timeout" in md


def test_expanded_event_kinds_and_matching():
    cal = Calendar((
        Event(dt.date(2026, 12, 7), "ma_event", frozenset({"TSLA", "SPCX"}), "Tesla-SpaceX merger talks break"),
        Event(dt.date(2026, 12, 8), "lockup_expiry", frozenset({"SPCX", "SPY"}), "SpaceX lockup"),
    ))
    assert cal.days(frozenset({"ma_event"}), "TSLA") == {dt.date(2026, 12, 7)}
    matched = cal.matching(frozenset({"ma_event", "lockup_expiry"}), "SPCX")
    assert len(matched) == 2


def test_expanded_universes_resolve_cleanly():
    for name in ("core", "mega", "sectors", "macro", "highbeta", "midcap", "all", "expanded"):
        assert name in UNIVERSES and len(UNIVERSES[name]) >= 10
    expanded = resolve_symbols("@expanded")
    assert len(expanded) == len(set(expanded))
    assert {"SPY", "TSLA", "XBI", "HYG", "PLTR", "CELH"} <= set(expanded)


def test_signed_pair_deployment_round_trip_and_collision(tmp_path):
    path = tmp_path / "deployments.json"
    deps = add_deployment((), Deployment("orb_pair", "TSLA", 0.25, "TSLQ"), known={"orb_pair", "orb"})
    save_deployments(path, deps)
    assert load_deployments(path) == (Deployment("orb_pair", "TSLA", 0.25, "TSLQ"),)

    # Cannot reuse either leg
    with pytest.raises(DeployError, match="TSLQ"):
        add_deployment(deps, Deployment("orb", "TSLQ", 0.2), known={"orb_pair", "orb"})
    # Same symbol for both legs rejected
    with pytest.raises(DeployError, match="must differ"):
        add_deployment((), Deployment("orb_pair", "TSLA", 0.2, "TSLA"), known={"orb_pair"})
    # Remove by inverse leg removes the pair deployment
    assert remove_deployment(deps, "tslq") == ()


def test_dashboard_exposes_and_updates_catalysts(tmp_path):
    save_catalysts(tmp_path / "catalysts.json", add_catalyst((), SAMPLE))
    snap = build_snapshot(tmp_path, fetch_broker=False)
    assert snap["catalyst_counts"] == {"proposed": 1}
    assert snap["catalysts"][0]["instrument"] == "TSLQ"

    with patch("trader.dashboard._restart_runner", return_value=(True, "ok")):
        status, _, raw = dispatch(
            tmp_path,
            "POST",
            "/api/catalysts/status",
            json.dumps({"id": SAMPLE.id, "status": "approved", "note": "owner ok"}).encode(),
            fetch_broker=False,
        )
    assert status == 200 and json.loads(raw)["status"] == "approved"
    assert load_catalysts(tmp_path / "catalysts.json")[0].status == "approved"


def _bars_15m(day: str, closes: list[float], highs: list[float] | None = None) -> pd.DataFrame:
    idx = pd.date_range(f"{day} 09:30", periods=len(closes), freq="15min", tz=MARKET_TZ)
    h = highs if highs is not None else [c + 0.2 for c in closes]
    return pd.DataFrame(
        {
            "Open": closes,
            "High": h,
            "Low": [c - 0.2 for c in closes],
            "Close": closes,
            "Volume": [10_000.0] * len(closes),
        },
        index=idx,
    )


def test_evaluate_catalyst_entry_breakout_and_wait():
    approved = replace(SAMPLE, status="approved")
    now = pd.Timestamp("2026-12-07 10:15", tz=MARKET_TZ)

    # Close below opening range high (10.5) -> stay flat
    flat_bars = _bars_15m("2026-12-07", [10.0, 10.2, 10.4], highs=[10.5, 10.3, 10.45])
    wait = evaluate_catalyst(approved, flat_bars, now_et=now, position_qty=0.0)
    assert wait.target == 0.0 and wait.next_status is None

    # Close above both ORH (10.5) and VWAP -> enter at catalyst.size & transition to active
    bo_bars = _bars_15m("2026-12-07", [10.0, 10.4, 10.8], highs=[10.5, 10.5, 10.9])
    enter = evaluate_catalyst(approved, bo_bars, now_et=now, position_qty=0.0)
    assert enter.target == pytest.approx(approved.size) and enter.next_status == "active"

    # Past expiry before entry -> expire without buying
    late = pd.Timestamp("2026-12-11 15:46", tz=MARKET_TZ)
    exp = evaluate_catalyst(approved, bo_bars, now_et=late, position_qty=0.0)
    assert exp.target == 0.0 and exp.next_status == "expired"


def test_evaluate_catalyst_active_stop_target_expiry_and_external_close():
    active = replace(SAMPLE, status="active", stop_pct=5.0, target_pct=12.0, expires="2026-12-11")
    bars = _bars_15m("2026-12-08", [10.0, 10.1])
    mid = pd.Timestamp("2026-12-08 11:00", tz=MARKET_TZ)

    # Inside bounds -> hold
    hold = evaluate_catalyst(active, bars, now_et=mid, position_qty=10.0, avg_entry_price=10.0, last_price=10.3)
    assert hold.target == pytest.approx(active.size) and hold.next_status is None

    # Stop loss hit (-5.5% <= -5%)
    stop = evaluate_catalyst(active, bars, now_et=mid, position_qty=10.0, avg_entry_price=10.0, last_price=9.45)
    assert stop.target == 0.0 and stop.next_status == "closed" and "stop hit" in stop.reason

    # Take profit hit (+12.5% >= +12%)
    tp = evaluate_catalyst(active, bars, now_et=mid, position_qty=10.0, avg_entry_price=10.0, last_price=11.25)
    assert tp.target == 0.0 and tp.next_status == "closed" and "target hit" in tp.reason

    # Expiry time stop at 15:45 ET on expires date
    exp_ts = pd.Timestamp("2026-12-11 15:45", tz=MARKET_TZ)
    exp = evaluate_catalyst(active, bars, now_et=exp_ts, position_qty=10.0, avg_entry_price=10.0, last_price=10.2)
    assert exp.target == 0.0 and exp.next_status == "expired"

    # Position manually closed externally
    ext = evaluate_catalyst(active, bars, now_et=mid, position_qty=0.0)
    assert ext.target == 0.0 and ext.next_status == "closed"
