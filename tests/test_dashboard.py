"""Tests for the local/VPN web dashboard server and actions."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import pytest

from trader import dashboard
from trader.dashboard import build_snapshot, dispatch, is_trusted_client, make_handler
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
    assert snap["slippage"]["count"] == 0
    assert snap["verification"]["rails"]["status"] == "missing"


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
        deploy = {"id": "2026-12-06-a", "strategy": "turn_of_month", "symbol": "DIA", "size": 0.18}
        code, res = _post(workspace, "/api/ideas/deploy", deploy)
        assert code != 200 and "blocked by overfit gate" in str(res)
        code, res = _post(workspace, "/api/ideas/deploy", {**deploy, "owner_override": "test"})
        assert code == 200 and res["ok"] is True
        snap = build_snapshot(workspace, fetch_broker=False)
        assert {d["symbol"] for d in snap["deployments"]} == {"TSLA", "DIA"}
        assert snap["ideas"][0]["status"] == "paper"

        code, res = _post(workspace, "/api/deployments/remove", {"symbol": "DIA"})
        assert code == 200 and res["ok"] is True
        snap = build_snapshot(workspace, fetch_broker=False)
        assert {d["symbol"] for d in snap["deployments"]} == {"TSLA"}


def test_snapshot_positions_and_open_orders_when_disconnected(workspace):
    snap = build_snapshot(workspace, fetch_broker=False)
    assert snap["broker_connected"] is False
    assert snap["positions"] == []
    assert snap["open_orders"] == []
    assert snap["account"]["cash_usd"] is None
    assert snap["account"]["positions_value_usd"] is None
    assert snap["deployments"][0]["position_usd"] is None
    assert snap["deployments"][0]["pending_order"] is None


def test_snapshot_positions_and_open_orders_from_broker(workspace):
    fake_broker = {
        "equity_usd": 100_050.0,
        "day_pnl_usd": 12.5,
        "cash_usd": 99_580.0,
        "positions": {
            "TSLA": {
                "symbol": "TSLA",
                "qty": 1.1,
                "avg_entry_price": 420.0,
                "current_price": 427.27,
                "market_value": 470.0,
                "unrealized_pl": 8.0,
                "unrealized_plpc": 1.73,
            },
            "SPY": {
                "symbol": "SPY",
                "qty": 0.5,
                "avg_entry_price": 600.0,
                "current_price": 602.0,
                "market_value": 301.0,
                "unrealized_pl": 1.0,
                "unrealized_plpc": 0.33,
            },
        },
        "open_orders": [
            {
                "id": "ord-pend-1",
                "symbol": "TSLA",
                "side": "buy",
                "status": "accepted",
                "notional_usd": 470.0,
                "qty": None,
                "limit_price": None,
                "submitted_at": "2026-12-04T21:00:01+00:00",
            },
            {
                "id": "ord-pend-2",
                "symbol": "QQQ",
                "side": "buy",
                "status": "accepted",
                "notional_usd": 500.0,
                "qty": None,
                "limit_price": None,
                "submitted_at": "2026-12-04T21:00:01+00:00",
            },
        ],
    }
    with patch("trader.dashboard._fetch_broker_state", return_value=fake_broker), patch(
        "trader.dashboard._cached_bars_for_trigger", return_value=None
    ):
        snap = build_snapshot(workspace, fetch_broker=True)

    assert snap["broker_connected"] is True
    assert snap["account"]["cash_usd"] == 99_580.0
    assert snap["account"]["positions_value_usd"] == 771.0
    assert snap["account"]["open_pnl_usd"] == 9.0
    assert [p["symbol"] for p in snap["positions"]] == ["TSLA", "SPY"]
    assert snap["positions"][0]["strategy"] == "orb"
    assert snap["positions"][0]["exit_rule"]
    assert snap["positions"][1]["strategy"] == "unmanaged"
    assert snap["positions"][1]["exit_rule"] == "unmanaged position"
    assert len(snap["open_orders"]) == 2
    assert snap["open_orders"][0]["strategy"] == "orb"
    assert snap["open_orders"][1]["strategy"] == "unmanaged"
    dep = snap["deployments"][0]
    assert dep["position_usd"] == 470.0
    assert dep["trigger_state"] == "LIVE"
    assert dep["trigger_detail"]
    assert dep["current_price"] == 427.27
    assert dep["pending_order"]["id"] == "ord-pend-1"


@pytest.mark.parametrize(
    ("addr", "trusted"),
    [
        ("127.0.0.1", True),
        ("::1", True),
        ("100.64.0.1", True),
        ("fd7a:115c:a1e0::1", True),
        ("192.168.1.10", False),
        ("100.128.0.1", False),
        ("not-an-ip", False),
    ],
)
def test_is_trusted_client(addr, trusted):
    assert is_trusted_client(addr) is trusted


def test_lan_clients_are_read_only(workspace, monkeypatch):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(workspace, fetch_broker=False))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(enabled: bool) -> int:
        req = urllib.request.Request(base + "/api/kill-switch", data=json.dumps({"enabled": enabled}).encode())
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status
        except urllib.error.HTTPError as error:
            with error:
                return error.code

    try:
        assert post(True) == 200
        assert (workspace / "KILL").exists()
        monkeypatch.setattr(dashboard, "is_trusted_client", lambda addr: False)
        assert post(False) == 403
        assert (workspace / "KILL").exists()
        with urllib.request.urlopen(base + "/", timeout=5) as resp:
            assert resp.status == 200
    finally:
        httpd.shutdown()
        httpd.server_close()
