"""Tests for catalyst post-mortems, archetype base rates, and open-catalyst dedup guard."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import pandas as pd
import pytest

from trader.catalyst_postmortem import (
    CatalystPostmortem,
    append_postmortem,
    archetype_stats,
    evaluate_catalyst_postmortem,
    load_postmortems,
    render_archetype_stats,
    render_postmortems,
)
from trader.catalysts import Catalyst, CatalystError, add_catalyst, set_catalyst_status
from trader.slippage import SlippageRecord

BASE = Catalyst(
    id="2026-12-01-cat-a",
    created="2026-12-01",
    symbol="TSLA",
    instrument="TSLA",
    direction="long",
    archetype="deal_break",
    headline="Sample catalyst headline",
    source="https://example.com/cat",
    thesis="Event repricing thesis.",
    entry_rule="Enter on confirmation.",
    stop_pct=5.0,
    target_pct=10.0,
    expires="2026-12-05",
    size=0.10,
    status="expired",
)


def _daily_bars(rows: list[tuple[str, float, float, float, float]]) -> pd.DataFrame:
    idx = pd.to_datetime([r[0] for r in rows]).tz_localize("America/New_York")
    return pd.DataFrame(
        {
            "Open": [r[1] for r in rows],
            "High": [r[2] for r in rows],
            "Low": [r[3] for r in rows],
            "Close": [r[4] for r in rows],
            "Volume": [1_000_000.0] * len(rows),
        },
        index=idx,
    )


def test_postmortem_counterfactual_target_stop_and_tiebreak():
    # Hits +10% target on day 3
    bars_tgt = _daily_bars([
        ("2026-12-01", 100, 101, 99, 100),
        ("2026-12-02", 100, 104, 98, 103),
        ("2026-12-03", 103, 112, 102, 109),
        ("2026-12-04", 109, 110, 105, 106),
    ])
    pm_tgt = evaluate_catalyst_postmortem(BASE, bars_tgt, graded_at="2026-12-06T00:00:00+00:00")
    assert pm_tgt.outcome == "hit_target"
    assert pm_tgt.return_pct == pytest.approx(10.0)
    assert pm_tgt.mfe_pct == pytest.approx(12.0)
    assert pm_tgt.thesis_correct is True
    assert pm_tgt.traded is False and pm_tgt.triggered is True

    # Same-day breach of BOTH stop (-5%) and target (+10%) must conservatively record hit_stop
    bars_both = _daily_bars([
        ("2026-12-01", 100, 101, 99, 100),
        ("2026-12-02", 100, 115, 94, 108),
    ])
    pm_both = evaluate_catalyst_postmortem(BASE, bars_both)
    assert pm_both.outcome == "hit_stop"
    assert pm_both.return_pct == pytest.approx(-5.0)
    assert pm_both.thesis_correct is False


def test_postmortem_counterfactual_expired_and_no_data():
    bars_up = _daily_bars([
        ("2026-12-01", 100, 101, 99, 100),
        ("2026-12-02", 100, 105, 98, 102),
        ("2026-12-03", 102, 106, 101, 104),
    ])
    pm_up = evaluate_catalyst_postmortem(BASE, bars_up)
    assert pm_up.outcome == "expired_profit" and pm_up.return_pct == pytest.approx(4.0)

    bars_dn = _daily_bars([
        ("2026-12-01", 100, 101, 99, 100),
        ("2026-12-02", 100, 101, 96, 97),
    ])
    pm_dn = evaluate_catalyst_postmortem(BASE, bars_dn)
    assert pm_dn.outcome == "expired_loss" and pm_dn.return_pct == pytest.approx(-3.0)

    pm_none = evaluate_catalyst_postmortem(BASE, None)
    assert pm_none.outcome == "no_data" and pm_none.triggered is False and pm_none.thesis_correct is None


def test_postmortem_realized_journal_fills():
    fills = (
        SlippageRecord("o1", "2026-12-02T14:30:00Z", "TSLA", "catalyst:2026-12-01-cat-a", "buy", None, 100.0, 100.0, 100.0, 2.0, "2026-12-02T14:30:01Z", 0.0, 0.0),
        SlippageRecord("o2", "2026-12-03T15:00:00Z", "TSLA", "catalyst:2026-12-01-cat-a", "sell", None, 110.0, 110.0, 110.0, 2.0, "2026-12-03T15:00:01Z", 0.0, 0.0),
    )
    bars = _daily_bars([
        ("2026-12-02", 100, 106, 99, 105),
        ("2026-12-03", 105, 112, 104, 109),
    ])
    pm = evaluate_catalyst_postmortem(BASE, bars, journal_fills=fills)
    assert pm.traded is True
    assert pm.outcome == "hit_target"
    assert pm.return_pct == pytest.approx(10.0)
    assert pm.mfe_pct == pytest.approx(12.0)
    assert pm.mae_pct == pytest.approx(-1.0)


def test_archetype_stats_dedup_persistence_and_size_scaling(tmp_path):
    path = tmp_path / "catalyst_postmortems.jsonl"

    def _pm(cid: str, arch: str, ret: float, outcome: str, traded: bool = False) -> CatalystPostmortem:
        return CatalystPostmortem(
            catalyst_id=cid,
            graded_at="2026-12-10T00:00:00+00:00",
            created="2026-12-01",
            expires="2026-12-05",
            symbol="SPY",
            instrument="SPY",
            direction="long",
            archetype=arch,
            catalyst_status="expired",
            traded=traded,
            triggered=True,
            entry_date="2026-12-02",
            entry_price=100.0,
            exit_date="2026-12-05",
            exit_price=100.0 + ret,
            return_pct=ret,
            mfe_pct=max(ret, 1.0),
            mae_pct=min(ret, -1.0),
            outcome=outcome,
            thesis_correct=ret > 0,
        )

    # Strong archetype (5 samples, 80% win, avg > 1.5%) -> suggested_size 0.15
    for i, r in enumerate((4.0, 3.0, 5.0, 2.0, -1.0)):
        append_postmortem(_pm(f"strong-{i}", "buyback", r, "expired_profit" if r > 0 else "expired_loss", traded=(i == 0)), path)
    # Duplicate id overwritten with newer value (should count once)
    append_postmortem(_pm("strong-0", "buyback", 6.0, "hit_target", traded=True), path)

    # Weak archetype (5 samples, 20% win, avg < 0) -> suggested_size 0.05
    for i, r in enumerate((-3.0, -2.0, -4.0, -1.0, 1.0)):
        append_postmortem(_pm(f"weak-{i}", "news_shock", r, "hit_stop" if r < 0 else "expired_profit"), path)

    # Small sample (2 samples) -> default 0.10
    append_postmortem(_pm("small-0", "spinoff", 5.0, "expired_profit"), path)
    append_postmortem(_pm("small-1", "spinoff", 3.0, "expired_profit"), path)

    loaded = load_postmortems(path)
    stats = {s.archetype: s for s in archetype_stats(loaded)}
    assert stats["buyback"].count == 5
    assert stats["buyback"].hit_rate_pct == pytest.approx(80.0)
    assert stats["buyback"].suggested_size == pytest.approx(0.15)
    assert stats["news_shock"].suggested_size == pytest.approx(0.05)
    assert stats["spinoff"].suggested_size == pytest.approx(0.10)

    assert "buyback" in render_postmortems(loaded[:2])
    assert "news_shock" in render_archetype_stats(list(stats.values()))


def test_add_catalyst_blocks_duplicate_open_symbol_direction():
    proposed = replace(BASE, id="2026-12-10-cat-a", created="2026-12-10", expires="2026-12-20", status="proposed")
    items = add_catalyst((), proposed)

    # Same symbol + direction while open -> blocked
    dup = replace(proposed, id="2026-12-12-cat-b", created="2026-12-12")
    with pytest.raises(CatalystError, match="already exists"):
        add_catalyst(items, dup)

    # Explicit override allowed
    assert len(add_catalyst(items, dup, allow_duplicate_symbol=True)) == 2

    # Opposite direction allowed
    opp = replace(dup, direction="short_via_inverse", instrument="TSLQ")
    assert len(add_catalyst(items, opp)) == 2

    # After closing/expiring original, same symbol + direction allowed again
    closed = set_catalyst_status(items, proposed.id, "expired", "done")
    assert len(add_catalyst(closed, dup)) == 2
