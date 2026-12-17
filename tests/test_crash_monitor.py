"""Tests for macro/credit crash monitor overlay (M1-M8 grading, persistence, staleness fail-open)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from trader.crash_monitor import (
    AMBER,
    GREEN,
    RED,
    current_exposure_multiplier,
    evaluate_signals,
    grade_value,
    level_and_multiplier,
    load_snapshot,
    render_snapshot,
    save_snapshot,
)


def test_grade_value_and_regime_thresholds():
    assert grade_value(20.0, 25.0, 35.0) == GREEN
    assert grade_value(25.0, 25.0, 35.0) == AMBER
    assert grade_value(38.0, 25.0, 35.0) == RED
    assert grade_value(None, 25.0, 35.0) == GREEN
    assert grade_value(-0.35, -0.30, -0.50, higher_is_worse=False) == AMBER
    assert grade_value(-0.55, -0.30, -0.50, higher_is_worse=False) == RED

    assert level_and_multiplier(0) == ("NORMAL", 1.0)
    assert level_and_multiplier(3) == ("NORMAL", 1.0)
    assert level_and_multiplier(4) == ("ELEVATED", 0.5)
    assert level_and_multiplier(6) == ("ELEVATED", 0.5)
    assert level_and_multiplier(7) == ("HIGH", 0.0)


def _calm_frames():
    idx = pd.bdate_range("2025-01-02", periods=260)
    up = np.linspace(100.0, 150.0, 260)
    prices = pd.DataFrame(
        {
            "QQQ": up,
            "SMH": np.linspace(100.0, 180.0, 260),
            "NVDA": up * 1.2,
            "AAPL": up,
            "MSFT": up,
            "AMZN": up,
            "META": up,
            "GOOGL": up,
            "TSLA": up,
            "ORCL": up,
            "CRWV": up,
            "NBIS": up,
            "^VIX": np.full(260, 15.0),
            "^MOVE": np.full(260, 95.0),
        },
        index=idx,
    )
    fred = pd.DataFrame(
        {
            "BAMLH0A0HYM2": np.full(260, 3.2),
            "BAMLH0A3HYC": np.full(260, 8.0),
            "BAMLC0A4CBBB": np.full(260, 1.1),
            "DGS10": np.full(260, 4.1),
        },
        index=idx,
    )
    return prices, fred


def test_evaluate_signals_normal_vs_high_stress():
    prices, fred = _calm_frames()
    calm = evaluate_signals(prices, fred)
    assert calm.score == 0 and calm.level == "NORMAL" and calm.exposure_multiplier == 1.0
    assert len(calm.signals) == 8
    assert "NORMAL" in render_snapshot(calm)

    # Inject credit blowout + VIX spike + semis/Mag7 breakdown -> HIGH (0.0x)
    stressed_p = prices.copy()
    stressed_f = fred.copy()
    stressed_f.loc[stressed_f.index[-1], "BAMLH0A0HYM2"] = 6.8  # RED (2)
    stressed_f.loc[stressed_f.index[-1], "BAMLH0A3HYC"] = 12.0  # RED (2)
    stressed_f.loc[stressed_f.index[-1], "BAMLC0A4CBBB"] = 2.0  # RED (2)
    stressed_p.loc[stressed_p.index[-1], "^VIX"] = 38.0  # RED (2)
    stressed = evaluate_signals(stressed_p, stressed_f)
    assert stressed.score >= 8 and stressed.level == "HIGH" and stressed.exposure_multiplier == 0.0


def test_snapshot_save_load_and_staleness_fail_open(tmp_path):
    prices, fred = _calm_frames()
    prices.loc[prices.index[-1], "^VIX"] = 38.0
    fred.loc[fred.index[-1], "BAMLH0A0HYM2"] = 6.8
    snap = evaluate_signals(prices, fred)
    assert snap.level == "ELEVATED" and snap.exposure_multiplier == 0.5

    p = tmp_path / "crash_monitor.json"
    save_snapshot(snap, p)
    mult, loaded = current_exposure_multiplier(p)
    assert mult == pytest.approx(0.5) and loaded is not None and loaded.score == snap.score

    # Stale snapshot (> 4 days old) fails open to 1.0
    future = dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=10)
    assert load_snapshot(p, max_age_days=4, now=future) is None
    assert current_exposure_multiplier(tmp_path / "missing.json") == (1.0, None)


def test_vix_term_backwardation_macro_context_and_legacy_json(tmp_path):
    prices, fred = _calm_frames()
    prices.loc[prices.index[-1], "^VIX"] = 20.0  # normally GREEN (< 25)
    fred["T10Y2Y"] = np.full(len(fred), -0.25)  # inverted
    fred["SAHMREALTIME"] = np.full(len(fred), 0.55)  # triggered

    contango = {
        "as_of": "2026-12-15",
        "vix": 20.0,
        "vix3m": 22.5,
        "ratio_vix_3m": 0.8889,
        "pctile_vix_3m_3y": 42.0,
        "shape": "full_contango",
        "backwardation": False,
    }
    snap_ok = evaluate_signals(prices, fred, vix_term=contango)
    m8_ok = [s for s in snap_ok.signals if s.id == "M8"][0]
    assert m8_ok.status == "GREEN" and snap_ok.score == 0
    assert "VIX/3M 0.89 (full_contango)" in m8_ok.reading
    assert len(snap_ok.macro_context) == 2
    assert all(item["flag"] == "RED" for item in snap_ok.macro_context)

    backw = {
        "as_of": "2026-12-15",
        "vix": 20.0,
        "vix3m": 18.8,
        "ratio_vix_3m": 1.0638,
        "pctile_vix_3m_3y": 95.0,
        "shape": "backwardation",
        "backwardation": True,
    }
    cftc = [{"market": "E-mini S&P 500", "net": 120000, "net_wk_chg": 5000, "net_pct_oi": 6.5, "pctile_3y": 92.0, "extreme": "LONG_CROWDED"}]
    snap_bw = evaluate_signals(prices, fred, vix_term=backw, cftc_positioning=cftc)
    m8_bw = [s for s in snap_bw.signals if s.id == "M8"][0]
    assert m8_bw.status == "AMBER" and snap_bw.score == 1

    # Round-trip new fields and check legacy JSON without extra keys
    p_new = tmp_path / "new.json"
    save_snapshot(snap_bw, p_new)
    loaded = load_snapshot(p_new)
    assert loaded is not None and loaded.vix_term is not None
    assert loaded.vix_term["backwardation"] is True
    assert len(loaded.cftc_positioning) == 1 and len(loaded.macro_context) == 2
    rendered = render_snapshot(loaded)
    assert "VIX Term Structure (Cboe" in rendered and "LONG_CROWDED" in rendered and "FRED Macro Context" in rendered

    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(
        '{"as_of": "2026-12-01", "generated_at": "2026-12-01T12:00:00+00:00", '
        '"score": 0, "level": "NORMAL", "exposure_multiplier": 1.0, "signals": []}'
    )
    legacy = load_snapshot(legacy_path, max_age_days=None)
    assert legacy is not None and legacy.vix_term is None and legacy.cftc_positioning == () and legacy.macro_context == ()
