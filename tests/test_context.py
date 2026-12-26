"""Tests for fuzzy idea dedup and compact canonical context brief."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from trader.catalyst_postmortem import CatalystPostmortem, append_postmortem
from trader.catalysts import Catalyst, save_catalysts
from trader.context import build_context_brief, render_context_brief
from trader.deploy import Deployment, save_deployments
from trader.ideas import (
    Idea,
    IdeaError,
    add_idea,
    find_similar_ideas,
    promote,
    record_rejected,
    render_rejected_log,
    save_ideas,
    set_status,
    sync_rejected_log,
)
from trader.verifier import TrialLedger

GRADES = {"edge": 4, "evidence": 3, "testability": 4, "asymmetry": 3, "novelty": 4}


def _make_idea(iid: str, title: str, symbols: tuple[str, ...], note: str = "") -> Idea:
    return Idea(
        id=iid,
        created=iid[:10],
        title=title,
        source=f"https://example.com/{iid}",
        edge="Named behavioral flow.",
        rules="Buy on confirmation. EVENT FILTER: skip FOMC.",
        symbols=symbols,
        status="graded",
        note=note,
        grades=GRADES,
        rationale="Solid setup.",
    )


def test_find_similar_ideas_and_add_idea_guard():
    ideas = add_idea((), _make_idea("2026-12-22-pm-i", "Muni closed-end funds January rebound", ("MUA", "NAD")))
    ideas = promote(ideas, top=0)  # -> shelved
    rej = _make_idea("2026-12-20-am-a", "Gold leads silver intraday catch-up", ("GLD", "SLV"))
    ideas = add_idea(ideas, rej)
    ideas = promote(ideas, top=1)  # -> proposed
    ideas = set_status(ideas, rej.id, "rejected", "PASS: IS loss")

    # Near duplicate re-proposal matches
    matches = find_similar_ideas(ideas, "Muni closed-end funds in January rebound", ("MUA", "MUB"))
    assert matches and matches[0][0].id == "2026-12-22-pm-i"

    # Unrelated idea does not match
    assert find_similar_ideas(ideas, "Dry bulk freight rates breakout", ("BDRY",)) == []

    # check_similar=True blocks with informative error including prior note
    dup = _make_idea("2026-12-25-am-x", "Gold leads silver catch-up", ("GLD", "SLV"))
    with pytest.raises(IdeaError, match="PASS: IS loss"):
        add_idea(ideas, dup, check_similar=True)

    # Default check_similar=False preserves legacy behavior
    assert len(add_idea(ideas, dup)) == 3


def test_context_brief_empty_and_populated(tmp_path):
    empty_brief = build_context_brief(tmp_path, today=dt.date(2026, 12, 25))
    empty_text = render_context_brief(empty_brief)
    assert "Trading Context Brief (2026-12-25)" in empty_text
    assert "none" in empty_text

    # Populate all canonical stores in tmp_path
    save_deployments(tmp_path / "deployments.json", (Deployment("orb", "TSLA", 0.47),))
    save_catalysts(
        tmp_path / "catalysts.json",
        (
            Catalyst(
                id="2026-12-20-cat-a",
                created="2026-12-20",
                symbol="MP",
                instrument="MP",
                direction="long",
                archetype="regulatory_shock",
                headline="Rare earth headline",
                source="https://example.com/mp",
                thesis="Supply risk.",
                entry_rule="Close > VWAP",
                stop_pct=5.0,
                target_pct=10.0,
                expires="2026-12-22",
                size=0.05,
                status="proposed",
            ),
        ),
    )
    append_postmortem(
        CatalystPostmortem(
            catalyst_id="2026-12-07-cat-a",
            graded_at="2026-12-12T00:00:00+00:00",
            created="2026-12-07",
            expires="2026-12-11",
            symbol="TSLA",
            instrument="TSLQ",
            direction="short_via_inverse",
            archetype="deal_break",
            catalyst_status="expired",
            traded=False,
            triggered=True,
            entry_date="2026-12-08",
            entry_price=10.0,
            exit_date="2026-12-11",
            exit_price=10.5,
            return_pct=5.0,
            mfe_pct=7.0,
            mae_pct=-1.0,
            outcome="expired_profit",
            thesis_correct=True,
        ),
        tmp_path / "registry" / "catalyst_postmortems.jsonl",
    )
    ideas = (
        Idea(
            id="2026-12-24-pm-a",
            created="2026-12-24",
            title="Rejected test idea",
            source="https://example.com/r",
            edge="Test",
            rules="Test",
            symbols=("SPY",),
            status="rejected",
            note="PASS: MCPT p=0.45",
            grades=GRADES,
            rationale="Weak timing.",
        ),
    )
    save_ideas(tmp_path / "ideas.json", ideas)

    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    (tmp_path / "config" / "verifier.json").write_text(
        json.dumps(
            {
                "holdout_start": "2026-06-01",
                "holdout_touches_per_30d": 4,
                "external_trials": 100,
                "dev": {
                    "min_trades": 30,
                    "min_sharpe": 0.5,
                    "folds": 5,
                    "min_positive_folds": 4,
                    "min_deflated_sharpe": 0.95,
                    "cost_stress_mult": 2.0,
                    "min_neighbour_share": 0.6,
                    "mcpt_permutations": 200,
                    "mcpt_max_pvalue": 0.05,
                },
                "holdout": {
                    "min_trades": 15,
                    "min_sharpe": 0.5,
                    "min_profit_factor": 1.2,
                    "min_deflated_sharpe": 0.90,
                    "worst_day_pct": -5.0,
                },
            }
        )
    )
    ledger = TrialLedger(tmp_path / "registry" / "trials.jsonl")
    ledger.append({"kind": "compare", "strategy": "orb", "symbol": "SPY", "dev": {"sharpe": 0.4}, "dev_sr_daily": 0.02})

    brief = build_context_brief(tmp_path, today=dt.date(2026, 12, 25))
    text = render_context_brief(brief)
    assert "orb:TSLA(47%)" in text
    assert "[STALE]" in text
    assert "deal_break: n=1 hit=100%" in text
    assert "PASS: MCPT p=0.45" in text
    assert "N=102" in text
    assert len(text.splitlines()) <= 80


def test_record_rejected_and_sync_rejected_log(tmp_path):
    adhoc = Idea(
        id="2026-12-25-adhoc-mom60",
        created="2026-12-25",
        title="60-day momentum rule on SPY",
        source="ad-hoc",
        edge="Trend crash filter",
        rules="Long if 60d return > 0",
        symbols=("SPY", "QQQ"),
        status="graded",  # forced to rejected by record_rejected
        note="REJECT: 2008-only edge | fails cross-asset",
    )
    ideas = record_rejected((), adhoc)
    assert len(ideas) == 1
    assert ideas[0].status == "rejected"

    # Duplicate id rejected
    with pytest.raises(IdeaError, match="already exists"):
        record_rejected(ideas, adhoc)

    # Empty note rejected
    with pytest.raises(IdeaError, match="note"):
        record_rejected(ideas, Idea(id="2026-12-25-adhoc-x", created="2026-12-25", title="X", source="s", edge="", rules="", symbols=("SPY",), note=" "))

    # Fuzzy dedupe catches re-proposals against ad-hoc rejected ideas
    matches = find_similar_ideas(ideas, "60-day momentum rule SPY", ("SPY",))
    assert matches and matches[0][0].id == "2026-12-25-adhoc-mom60"

    # Markdown log renders cleanly with escaped pipes and excludes non-rejected
    ideas = add_idea(ideas, _make_idea("2026-12-24-pm-z", "Active graded idea", ("DIA",)))
    out = sync_rejected_log(ideas, tmp_path / "REJECTED.md")
    md = out.read_text()
    assert "Total rejected: **1**" in md
    assert "2026-12-25-adhoc-mom60" in md
    assert r"2008-only edge \| fails cross-asset" in md
    assert "Active graded idea" not in md
    assert md == render_rejected_log(ideas)
