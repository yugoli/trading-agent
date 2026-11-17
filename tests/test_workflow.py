"""Tests for the idea queue, deployments list and live status reports."""

import pytest

from trader.deploy import Deployment, DeployError, add_deployment, load_deployments, remove_deployment, save_deployments
from trader.ideas import Idea, IdeaError, add_idea, load_ideas, save_ideas, set_status
from trader.risk import RiskLimits
from trader.status import AccountStatus, DeploymentStatus, Fill, day_pnl, render_report

IDEA = Idea(
    id="2026-11-17-a",
    created="2026-11-17",
    title="Gap and go",
    source="https://github.com/example/gap-and-go",
    edge="Behavioral: gaps on volume continue.",
    rules="Buy gap-ups over 2% on a break of the first 5m high.",
    symbols=("TSLA", "NVDA"),
)


# --- ideas ------------------------------------------------------------------


def test_ideas_round_trip(tmp_path):
    path = tmp_path / "ideas.json"
    assert load_ideas(path) == ()
    save_ideas(path, add_idea((), IDEA))
    assert load_ideas(path) == (IDEA,)


def test_add_idea_rejects_duplicates():
    ideas = add_idea((), IDEA)
    with pytest.raises(IdeaError, match="already"):
        add_idea(ideas, IDEA)
    same_source = Idea(**{**IDEA.__dict__, "id": "other"})
    with pytest.raises(IdeaError, match="source"):
        add_idea(ideas, same_source)


def test_add_idea_requires_edge():
    with pytest.raises(IdeaError, match="edge"):
        add_idea((), Idea(**{**IDEA.__dict__, "edge": " "}))


def test_status_flow_and_immutability():
    ideas = add_idea((), IDEA)
    approved = set_status(ideas, IDEA.id, "approved", "looks testable")
    assert ideas[0].status == "proposed"  # original untouched
    assert approved[0].status == "approved" and approved[0].note == "looks testable"
    done = set_status(set_status(approved, IDEA.id, "backtested"), IDEA.id, "paper")
    assert done[0].status == "paper"


@pytest.mark.parametrize("target", ["paper", "backtested", "retired", "bogus"])
def test_status_rejects_skipping_approval(target):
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
        DeploymentStatus("orb", "TSLA", 0.47, position_usd=470.0, day_pnl_usd=12.5, buys=1, sells=0, blocked=0, evaluations=40),
        DeploymentStatus("gap_fade", "MSFT", 0.5, position_usd=0.0, day_pnl_usd=-3.0, buys=1, sells=1, blocked=2, evaluations=40),
    )
    text = render_report("midday", "2026-11-17 12:30 ET", account, limits, rows)
    assert "Midday report" in text and "2026-11-17 12:30 ET" in text
    assert "orb" in text and "TSLA" in text and "+12.50" in text and "-3.00" in text
    assert "OK" in text


def test_render_report_flags_breaches_and_empty():
    limits = RiskLimits(1000, 50, 10, 120, max_drawdown_usd=100)
    account = AccountStatus(equity_usd=99_880.0, day_pnl_usd=-55.0, drawdown_usd=120.0, kill_switch=True)
    text = render_report("eod", "2026-11-17 16:10 ET", account, limits, ())
    assert "EOD report" in text
    assert "daily loss limit hit" in text and "drawdown limit hit" in text and "KILL" in text
    assert "No strategies deployed" in text
