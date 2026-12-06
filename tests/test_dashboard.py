"""Tests for the local/VPN web dashboard server and actions."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from trader.dashboard import build_snapshot, dispatch
from trader.deploy import Deployment, save_deployments
from trader.ideas import Idea, add_idea, promote, save_ideas, set_status
from trader.journal import Journal
from trader.risk import Decision, OrderIntent


@pytest.fixture()
def workspace(tmp_path):
    save_deployments(tmp_path / "deployments.json", (Deployment("orb", "TSLA", 0.47),))
    idea = Idea(
        id="2026-12-06-a",
        created="2026-12-06",
        title="Test Winner",
        source="https://example.com/winner",
        edge="Behavioral edge.",
        rules="Buy open, sell close.",
        symbols=("DIA", "SPY"),
        status="graded",
        grades={"edge": 4, "evidence": 4, "testability": 5, "asymmetry": 3, "novelty": 4},
        rationale="Strong evidence.",
    )
    ideas = set_status(promote(add_idea((), idea)), idea.id, "backtested", "POOLED PAPER turn_of_month DIA +13%")
    save_ideas(tmp_path / "ideas.json", ideas)

    j = Journal(tmp_path / "journal.db")
    j.record_equity(100_015.0)
    j.record("TSLA", "orb", 0.47, OrderIntent("TSLA", "buy", 470.0, 1.0), Decision(True, "ok"), "ord-1")

    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "paper.log").write_text("2026-12-06 08:00:00,000 INFO market closed; sleeping\n")
    (tmp_path / "reports" / "charts").mkdir(parents=True)
    (tmp_path / "reports" / "charts" / "turn_of_month-DIA.png").write_bytes(b"\x89PNG\r\n\x1a\nFAKE")
    return tmp_path


def _post(workspace, path: str, body: dict) -> tuple[int, dict]:
    status, _, raw = dispatch(workspace, "POST", path, json.dumps(body).encode(), fetch_broker=False)
    return status, json.loads(raw)


def test_build_snapshot_reads_journal_deployments_and_ideas(workspace):
    snap = build_snapshot(workspace, fetch_broker=False)
    assert snap["account"]["equity_usd"] == 100_015.0
    assert snap["account"]["net_pnl_usd"] == 15.0
    assert len(snap["deployments"]) == 1 and snap["deployments"][0]["symbol"] == "TSLA"
    assert snap["idea_counts"]["backtested"] == 1
    assert "/charts/backtest/turn_of_month-DIA.png" in snap["ideas"][0]["charts"]


def test_dashboard_serves_html_status_and_safe_charts(workspace):
    status, ctype, body = dispatch(workspace, "GET", "/", fetch_broker=False)
    assert status == 200 and "text/html" in ctype and b"Trading Agent Cockpit" in body

    status, ctype, body = dispatch(workspace, "GET", "/api/status", fetch_broker=False)
    assert status == 200 and json.loads(body)["deployments"][0]["strategy"] == "orb"

    status, ctype, body = dispatch(workspace, "GET", "/charts/backtest/turn_of_month-DIA.png", fetch_broker=False)
    assert status == 200 and ctype == "image/png" and body.startswith(b"\x89PNG")

    # Path traversal blocked
    status, _, _ = dispatch(workspace, "GET", "/charts/backtest/../../.env", fetch_broker=False)
    assert status == 404


def test_dashboard_actions_kill_switch_deploy_and_remove(workspace):
    code, res = _post(workspace, "/api/kill-switch", {"enabled": True})
    assert code == 200 and res["kill_switch"] is True and (workspace / "KILL").exists()
    code, res = _post(workspace, "/api/kill-switch", {"enabled": False})
    assert code == 200 and res["kill_switch"] is False and not (workspace / "KILL").exists()

    with patch("trader.dashboard._restart_runner", return_value=(True, "ok")):
        code, res = _post(
            workspace,
            "/api/ideas/deploy",
            {"id": "2026-12-06-a", "strategy": "turn_of_month", "symbol": "DIA", "size": 0.18},
        )
        assert code == 200 and res["ok"] is True
        snap = build_snapshot(workspace, fetch_broker=False)
        assert {d["symbol"] for d in snap["deployments"]} == {"TSLA", "DIA"}
        assert snap["ideas"][0]["status"] == "paper"

        code, res = _post(workspace, "/api/deployments/remove", {"symbol": "DIA"})
        assert code == 200 and res["ok"] is True
        snap = build_snapshot(workspace, fetch_broker=False)
        assert {d["symbol"] for d in snap["deployments"]} == {"TSLA"}
