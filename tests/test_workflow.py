"""Tests for the idea queue, deployments list and live status reports."""

from dataclasses import replace

import numpy as np
import pandas as pd
import json

import pytest

from trader.charts import equity_chart, ranking_chart, top_ideas_chart
from trader.deploy import Deployment, DeployError, add_deployment, load_deployments, remove_deployment, save_deployments, shadow_deployment
from trader.ideas import RUBRIC, Idea, IdeaError, add_idea, grade_idea, load_ideas, promote, save_ideas, score, set_status, unshelve
from trader.risk import RiskLimits
from trader.status import AccountStatus, DeploymentStatus, Fill, day_pnl, render_report

GRADES = {"edge": 4, "evidence": 3, "testability": 5, "asymmetry": 2, "novelty": 4}

IDEA = Idea(
    id="2026-11-17-a",
    created="2026-11-17",
    title="Gap and go",
    source="https://github.com/example/gap-and-go",
    edge="Behavioral: gaps on volume continue.",
    rules="Buy gap-ups over 2% on a break of the first 5m high.",
    symbols=("TSLA", "NVDA"),
    status="graded",
    grades=GRADES,
    rationale="Clear rules, thin evidence.",
)


def _idea(suffix: str, **grades: int) -> Idea:
    return replace(IDEA, id=f"2026-11-17-{suffix}", source=f"https://example.com/{suffix}", grades={**GRADES, **grades})


# --- ideas ------------------------------------------------------------------


def test_ideas_round_trip(tmp_path):
    path = tmp_path / "ideas.json"
    assert load_ideas(path) == ()
    save_ideas(path, add_idea((), IDEA))
    assert load_ideas(path) == (IDEA,)


def test_load_ideas_accepts_ungraded_legacy_rows(tmp_path):
    path = tmp_path / "ideas.json"
    path.write_text(
        '[{"id": "old", "created": "2026-11-16", "title": "t", "source": "s", "edge": "e", "rules": "r",'
        ' "symbols": ["SPY"], "status": "proposed", "note": ""}]'
    )
    (legacy,) = load_ideas(path)
    assert legacy.grades == {} and score(legacy.grades) == 0.0


def test_add_idea_rejects_duplicates():
    ideas = add_idea((), IDEA)
    with pytest.raises(IdeaError, match="already"):
        add_idea(ideas, IDEA)
    with pytest.raises(IdeaError, match="source"):
        add_idea(ideas, replace(IDEA, id="other"))


def test_add_idea_requires_edge():
    with pytest.raises(IdeaError, match="edge"):
        add_idea((), replace(IDEA, edge=" "))


@pytest.mark.parametrize(
    "grades",
    [{}, {**GRADES, "edge": 6}, {**GRADES, "edge": -1}, {k: v for k, v in GRADES.items() if k != "novelty"}, {**GRADES, "vibes": 5}],
)
def test_add_idea_requires_complete_valid_grades(grades):
    with pytest.raises(IdeaError, match="grade"):
        add_idea((), replace(IDEA, grades=grades))


def test_score_is_weighted_percentage():
    assert score({name: 5 for name in RUBRIC}) == 100.0
    assert score({name: 0 for name in RUBRIC}) == 0.0
    # (4*5 + 3*5 + 5*4 + 2*3 + 4*3) / (20 * 5) = 73 / 100
    assert score(GRADES) == pytest.approx(73.0)


def test_promote_takes_top_three_and_shelves_the_rest():
    pool = ()
    for suffix, edge in (("a", 5), ("b", 1), ("c", 4), ("d", 3), ("e", 2)):
        pool = add_idea(pool, _idea(suffix, edge=edge, evidence=4))
    result = promote(pool)
    by_status = {status: sorted(i.id[-1] for i in result if i.status == status) for status in ("proposed", "shelved")}
    assert by_status == {"proposed": ["a", "c", "d"], "shelved": ["b", "e"]}
    assert all(i.status == "graded" for i in pool)  # input untouched


def test_promote_skips_ideas_below_minimum_score():
    weak = {name: 2 for name in RUBRIC}  # 40/100
    pool = add_idea(add_idea((), _idea("a")), replace(_idea("b"), grades=weak))
    result = promote(pool)
    assert [i.status for i in result] == ["proposed", "shelved"]


def test_promote_leaves_decided_ideas_alone():
    approved = set_status(promote(add_idea((), IDEA)), IDEA.id, "approved")
    assert promote(approved) == approved


def test_grade_idea_regrades_legacy_proposed_into_pool():
    legacy = replace(IDEA, status="proposed", grades={}, rationale="")
    regraded = grade_idea((legacy,), legacy.id, GRADES, "second look")
    assert regraded[0].status == "graded" and regraded[0].grades == GRADES
    with pytest.raises(IdeaError, match="already graded"):
        grade_idea(promote(regraded), legacy.id, GRADES, "again")


def test_status_flow_and_immutability():
    ideas = promote(add_idea((), IDEA))
    approved = set_status(ideas, IDEA.id, "approved", "looks testable")
    assert ideas[0].status == "proposed"  # original untouched
    assert approved[0].status == "approved" and approved[0].note == "looks testable"
    done = set_status(set_status(approved, IDEA.id, "backtested"), IDEA.id, "paper")
    assert done[0].status == "paper"


def test_auto_backtest_flow_and_unshelve():
    # proposed -> backtested (automated) -> approved (owner) -> paper
    ideas = promote(add_idea((), IDEA))
    bt = set_status(ideas, IDEA.id, "backtested", "PAPER PF=1.5")
    assert bt[0].status == "backtested"
    appr = set_status(bt, IDEA.id, "approved")
    assert set_status(appr, IDEA.id, "paper")[0].status == "paper"

    # unshelve brings >=60 shelved ideas back to graded, leaves <60 shelved
    weak = {name: 2 for name in RUBRIC}  # 40/100
    pool = ()
    for suffix, edge in (("a", 5), ("b", 4), ("c", 4), ("d", 3)):
        pool = add_idea(pool, _idea(suffix, edge=edge, evidence=4))
    pool = add_idea(pool, replace(_idea("e"), grades=weak))
    decided = promote(pool, top=3)
    revived = unshelve(decided, min_score=60.0)
    by_id = {i.id[-1]: i.status for i in revived}
    assert by_id["d"] == "graded" and by_id["e"] == "shelved"


@pytest.mark.parametrize("target", ["approved", "paper", "backtested", "retired", "bogus"])
def test_status_rejects_skipping_promotion_and_approval(target):
    with pytest.raises(IdeaError):
        set_status(add_idea((), IDEA), IDEA.id, target)


def test_status_unknown_id():
    with pytest.raises(IdeaError, match="no idea"):
        set_status((), "missing", "approved")


def test_load_ideas_rejects_corrupt_file(tmp_path):
    path = tmp_path / "ideas.json"
    path.write_text("{not json")
    with pytest.raises(IdeaError, match="read"):
        load_ideas(path)


# --- charts -----------------------------------------------------------------


def _is_png(path) -> bool:
    return path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size > 5000


def test_idea_charts_written(tmp_path):
    pool = ()
    for suffix, edge in (("a", 5), ("b", 1), ("c", 4), ("d", 3)):
        pool = add_idea(pool, _idea(suffix, edge=edge, evidence=4))
    ranked = promote(pool)
    ranking, top = tmp_path / "ranking.png", tmp_path / "top.png"
    ranking_chart(ranked, ranking)
    top_ideas_chart(ranked, top)
    assert _is_png(ranking) and _is_png(top)

    # Post-backtest chart (mix of PAPER winner, rejected, shelved) renders cleanly
    decided = set_status(ranked, "2026-11-17-a", "backtested", "PAPER")
    decided = set_status(decided, "2026-11-17-c", "rejected", "PASS: PF 0.9")
    post_ranking = tmp_path / "post-ranking.png"
    ranking_chart(decided, post_ranking)
    assert _is_png(post_ranking)


def test_top_chart_needs_promoted_ideas(tmp_path):
    with pytest.raises(ValueError, match="promoted"):
        top_ideas_chart(add_idea((), IDEA), tmp_path / "top.png")


def test_equity_chart_written(tmp_path):
    days = pd.date_range("2026-01-01", periods=120, freq="D")
    strategy = pd.Series(np.linspace(100, 112, 120), index=days)
    benchmark = pd.Series(np.linspace(100, 105, 120), index=days)
    out = tmp_path / "equity.png"
    equity_chart(strategy, benchmark, days[84], "orb on TSLA", out)
    assert _is_png(out)


# --- deployments ------------------------------------------------------------


def test_deployments_round_trip(tmp_path):
    path = tmp_path / "deployments.json"
    assert load_deployments(path) == ()
    deployments = add_deployment((), Deployment("orb", "TSLA", 0.47), known={"orb"})
    save_deployments(path, deployments)
    assert load_deployments(path) == (Deployment("orb", "TSLA", 0.47),)


def test_one_strategy_per_symbol():
    deployments = add_deployment((), Deployment("orb", "TSLA", 0.47), known={"orb", "noise_breakout"})
    with pytest.raises(DeployError, match="TSLA"):
        add_deployment(deployments, Deployment("noise_breakout", "TSLA", 0.4), known={"orb", "noise_breakout"})


@pytest.mark.parametrize("bad", [Deployment("nope", "TSLA", 0.5), Deployment("orb", "TSLA", 0.0), Deployment("orb", "TSLA", 1.5)])
def test_deployment_validation(bad):
    with pytest.raises(DeployError):
        add_deployment((), bad, known={"orb"})


def test_remove_deployment():
    deployments = add_deployment((), Deployment("orb", "TSLA", 0.47), known={"orb"})
    assert remove_deployment(deployments, "tsla") == ()
    with pytest.raises(DeployError):
        remove_deployment(deployments, "AAPL")


# --- status -----------------------------------------------------------------


def test_day_pnl_round_trip_flat():
    fills = (Fill("buy", 2.0, 100.0), Fill("sell", 2.0, 103.0))
    assert day_pnl(fills, position_qty=0.0, last_price=0.0, prior_close=0.0) == pytest.approx(6.0)


def test_day_pnl_open_position_marked_to_market():
    fills = (Fill("buy", 2.0, 100.0),)
    assert day_pnl(fills, position_qty=2.0, last_price=98.0, prior_close=0.0) == pytest.approx(-4.0)


def test_day_pnl_carried_position():
    # held 3 overnight from a 50.0 close, sold 1 at 52, rest marked at 51
    fills = (Fill("sell", 1.0, 52.0),)
    assert day_pnl(fills, position_qty=2.0, last_price=51.0, prior_close=50.0) == pytest.approx(2.0 + 2.0)


def test_render_report_contents():
    limits = RiskLimits(1000, 50, 10, 120, max_drawdown_usd=100)
    account = AccountStatus(equity_usd=100_012.5, day_pnl_usd=12.5, drawdown_usd=0.0, kill_switch=False)
    rows = (
        DeploymentStatus(
            "orb", "TSLA", 0.47, position_usd=470.0, day_pnl_usd=12.5, buys=1, sells=0, blocked=0, evaluations=40,
            qty=2.0, entry_price=228.75, current_price=235.0, open_pnl_usd=12.5, open_pnl_pct=2.73,
            trigger_state="LIVE", trigger_detail="stop <= $225.00, target >= $240.00",
            fills=(Fill("buy", 2.0, 228.75),),
        ),
        DeploymentStatus(
            "gap_fade", "MSFT", 0.5, position_usd=0.0, day_pnl_usd=-3.0, buys=1, sells=1, blocked=2, evaluations=40,
            current_price=415.0, trigger_state="Watching", trigger_detail="buy if RSI(2) < 10 (now 48.0)",
        ),
    )
    text = render_report("midday", "2026-11-17 12:30 ET", account, limits, rows)
    assert "Midday report" in text and "2026-11-17 12:30 ET" in text
    assert "Summary:" in text and "drawdown from peak $0.00" in text
    assert "## 1. Live Open Positions" in text
    assert "## 2. Trades Executed Today" in text
    assert "## 3. Watching — Not In Trade" in text
    assert "orb" in text and "TSLA" in text and "+12.50" in text and "-3.00" in text
    assert "$228.75" in text and "$235.00" in text and "stop <= $225.00" in text
    assert "buy if RSI(2) < 10" in text
    assert "BUY 2 @ $228.75" in text
    assert "OK" in text


def test_render_report_flags_breaches_and_empty():
    limits = RiskLimits(1000, 50, 10, 120, max_drawdown_usd=100)
    account = AccountStatus(equity_usd=99_880.0, day_pnl_usd=-55.0, drawdown_usd=120.0, kill_switch=True)
    text = render_report("eod", "2026-11-17 16:10 ET", account, limits, ())
    assert "EOD report" in text
    assert "daily loss limit hit" in text and "drawdown limit hit" in text and "KILL" in text
    assert "No strategies deployed" in text


def test_shadow_mode_round_trips_and_paper_rows_stay_unchanged(tmp_path):
    path = tmp_path / "d.json"
    deps = shadow_deployment((Deployment("orb", "TSLA", 0.1), Deployment("orb", "QQQ", 0.1)), "tsla")
    save_deployments(path, deps)
    assert load_deployments(path) == deps and deps[0].is_shadow and not deps[1].is_shadow
    assert "mode" not in json.loads(path.read_text())[1]
    with pytest.raises(DeployError, match="mode"):
        Deployment("orb", "TSLA", 0.1, mode="live")
