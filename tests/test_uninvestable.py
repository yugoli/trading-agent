"""Tests for fund-uninvestable universes, ADV filter, odd-lot/spin-off EDGAR scanners, and capacity moat."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from trader import strategies  # noqa: F401
from trader.catalysts import scan_edgar_odd_lot_tenders, scan_edgar_spinoffs
from trader.cef import ALL_CEF_UNIVERSE, CEF_UNIVERSE, MUNI_CEF_UNIVERSE
from trader.ideas import Idea, IdeaError, add_idea, load_ideas, save_ideas
from trader.report import UNIVERSES, avg_dollar_volume, resolve_symbols, run_comparison_dev_only


def test_uninvestable_universes_resolve_and_dedup():
    for name in ("muni_cef", "all_cef", "bdc", "smallcap", "small_etf", "uninvestable"):
        assert name in UNIVERSES and len(UNIVERSES[name]) >= 15
    assert set(CEF_UNIVERSE) | set(MUNI_CEF_UNIVERSE) == set(ALL_CEF_UNIVERSE)
    uninv = resolve_symbols("@uninvestable")
    assert len(uninv) == len(set(uninv))
    assert {"CSQ", "NAD", "ARCC", "CALM", "CSD"} <= set(uninv)


def test_avg_dollar_volume_and_dev_only_adv_bounds(monkeypatch):
    idx = pd.bdate_range("2025-01-02", periods=30, tz="America/New_York")

    def _bars(price: float, vol: float) -> pd.DataFrame:
        return pd.DataFrame(
            {"Open": price, "High": price + 0.5, "Low": price - 0.5, "Close": price, "Volume": vol},
            index=idx,
        )

    by_sym = {
        "MEGA": _bars(100.0, 5_000_000.0),   # $500M ADV -> too big
        "SMALL": _bars(20.0, 500_000.0),     # $10M ADV  -> sweet spot
        "DEAD": _bars(1.0, 100_000.0),       # $0.1M ADV -> too thin
    }
    assert avg_dollar_volume(by_sym["SMALL"]) == pytest.approx(10_000_000.0)

    import trader.report as report_mod

    monkeypatch.setattr(report_mod, "load_bars", lambda sym, *a, **kw: by_sym[sym])
    rows = run_comparison_dev_only(
        ["MEGA", "SMALL", "DEAD"],
        30,
        "yahoo",
        str(idx[20].date()),
        cost_bps=10.0,
        only_strategies={"sma_cross"},
        folds=2,
        min_adv_usd=1_000_000.0,
        max_adv_usd=50_000_000.0,
    )
    assert [r.symbol for r in rows] == ["SMALL"]


def test_scan_edgar_odd_lot_tenders_and_spinoffs():
    odd_lot_resp = MagicMock()
    odd_lot_resp.json.return_value = {
        "hits": {
            "hits": [
                {
                    "_source": {
                        "form": "SC TO-I",
                        "display_names": ["TinyCo Inc (TINY) (CIK 0001234567)"],
                        "file_date": "2026-12-23",
                        "ciks": ["0001234567"],
                    }
                }
            ]
        }
    }
    odd_lot_resp.raise_for_status.return_value = None

    spin_resp = MagicMock()
    spin_resp.json.return_value = {
        "hits": {
            "hits": [
                {
                    "_source": {
                        "form": "10-12B",
                        "display_names": ["SpinNew Corp (SPN) (CIK 0007654321)"],
                        "file_date": "2026-12-20",
                        "ciks": ["0007654321"],
                    }
                }
            ]
        }
    }
    spin_resp.raise_for_status.return_value = None

    with patch("requests.get", side_effect=[odd_lot_resp, spin_resp]):
        oddlots = scan_edgar_odd_lot_tenders(days=7)
        spins = scan_edgar_spinoffs(days=14)

    assert len(oddlots) == 1
    assert oddlots[0].source_kind == "sec_odd_lot"
    assert oddlots[0].archetype == "odd_lot_tender"
    assert oddlots[0].symbols == ("TINY",)
    assert oddlots[0].direction == "long"

    assert len(spins) == 1
    assert spins[0].source_kind == "sec_spinoff"
    assert spins[0].archetype == "spinoff_form10"
    assert spins[0].symbols == ("SPN",)
    assert spins[0].direction == "long"


def test_idea_capacity_moat_round_trip_and_guard(tmp_path):
    grades = {"edge": 4, "evidence": 4, "testability": 4, "asymmetry": 3, "novelty": 4}
    no_moat = Idea(
        id="2026-12-25-a",
        created="2026-12-25",
        title="Muni CEF Jan rebound",
        source="https://example.com/muni",
        edge="Dec tax-loss selling reverses in Jan.",
        rules="Buy Dec 24 close, sell Jan 31.",
        symbols=("NAD", "NZF"),
        status="graded",
        grades=grades,
        rationale="Retail flow.",
    )
    with pytest.raises(IdeaError, match="capacity-moat"):
        add_idea((), no_moat, require_capacity_moat=True)

    with_moat = Idea(
        id="2026-12-25-b",
        created="2026-12-25",
        title="Muni CEF Jan rebound",
        source="https://example.com/muni2",
        edge="Dec tax-loss selling reverses in Jan.",
        rules="Buy Dec 24 close, sell Jan 31.",
        symbols=("NAD", "NZF"),
        status="graded",
        grades=grades,
        rationale="Retail flow.",
        capacity_moat="ADV ~$3M/day; sub-$200k capacity.",
    )
    saved = add_idea((), with_moat, require_capacity_moat=True)
    path = tmp_path / "ideas.json"
    save_ideas(path, saved)
    assert load_ideas(path)[0].capacity_moat == "ADV ~$3M/day; sub-$200k capacity."
