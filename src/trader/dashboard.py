"""Local/VPN web dashboard for trading-agent (stdlib HTTP server, zero extra dependencies).

Binds to 0.0.0.0:8787 by default so it is reachable over LAN (<host>.local:8787) and
Tailscale/WireGuard VPN without exposing anything to the public internet. LAN clients are read-only:
POSTs are accepted from loopback and tailnet peers only.
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import json
import os
import re
import sqlite3
import subprocess
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd

from trader import strategies  # noqa: F401
from trader.bars import MARKET_TZ
from trader.deploy import (
    DEPLOYMENTS_FILE,
    Deployment,
    DeployError,
    add_deployment,
    load_deployments,
    remove_deployment,
    save_deployments,
)
from dataclasses import asdict
from trader.catalysts import CATALYSTS_FILE, CatalystError, load_catalysts, save_catalysts, set_catalyst_status
from trader.crash_monitor import CRASH_MONITOR_FILE, load_snapshot as load_crash_snapshot
from trader.ideas import IDEAS_FILE, REJECTED_LOG_FILE, IdeaError, load_ideas, ranked, save_ideas, score, set_status, sync_rejected_log
from trader.overfit_gate import require_gate
from trader.rails import RAILS_HASH_PATH, RAILS_PATH, RailsTampered, load_rails, rails_hash
from trader.sessions import seconds_until_active, session_phase
from trader.slippage import summarize as summarize_slippage
from trader.strategy import REGISTRY
from trader.triggers import TriggerSnapshot, describe_trigger
from trader.verifier import TRIAL_LEDGER_PATH, VERIFIER_RULES_PATH, TrialLedger, load_verifier_rules

UI_FILE = Path(__file__).with_name("dashboard_ui.html")
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8787
INITIAL_PAPER_EQUITY = 100_000.0
BROKER_CACHE_TTL_S = 30.0
BARS_CACHE_TTL_S = 60.0

_BROKER_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_BARS_CACHE: dict[tuple[str, str, str], tuple[float, pd.DataFrame | None]] = {}


# Loopback also covers Tailscale Serve, which proxies from 127.0.0.1.
_TRUSTED_NETS = tuple(
    ipaddress.ip_network(n) for n in ("127.0.0.0/8", "::1/128", "100.64.0.0/10", "fd7a:115c:a1e0::/48")
)


def is_trusted_client(addr: str) -> bool:
    """True for loopback and tailnet peers. The dashboard binds 0.0.0.0, so LAN clients are not trusted."""
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    return any(ip in net for net in _TRUSTED_NETS)


def _runner_pid() -> int | None:
    try:
        out = subprocess.run(
            ["pgrep", "-f", "bin/trader paper"], capture_output=True, text=True, timeout=3, check=False
        )
        pids = [int(p) for p in out.stdout.split() if p.isdigit()]
        return pids[0] if pids else None
    except Exception:
        return None


def _restart_runner() -> tuple[bool, str]:
    uid = os.getuid()
    try:
        res = subprocess.run(
            ["launchctl", "kickstart", "-k", f"gui/{uid}/com.trading-agent.paper"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            return True, "Paper runner restarted."
        return False, (res.stderr or res.stdout or f"launchctl exit {res.returncode}").strip()
    except Exception as error:
        return False, str(error)


def _fetch_broker_state() -> dict[str, Any] | None:
    """Best-effort cached read of Alpaca paper account + open positions (never raises)."""
    now = time.monotonic()
    if _BROKER_CACHE["data"] is not None and (now - _BROKER_CACHE["ts"]) < BROKER_CACHE_TTL_S:
        return _BROKER_CACHE["data"]
    if not (os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY")):
        return None
    try:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest
        from trader.live import _paper_client

        client = _paper_client()
        acct = client.get_account()
        positions = {}
        for pos in client.get_all_positions():
            sym = pos.symbol.upper()
            positions[sym] = {
                "symbol": sym,
                "qty": float(pos.qty),
                "avg_entry_price": float(pos.avg_entry_price),
                "current_price": float(pos.current_price),
                "market_value": float(pos.market_value),
                "unrealized_pl": float(pos.unrealized_pl),
                "unrealized_plpc": float(pos.unrealized_plpc) * 100.0,
            }
        open_orders = []
        for o in client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN)):
            open_orders.append(
                {
                    "id": str(o.id),
                    "symbol": str(o.symbol).upper(),
                    "side": str(getattr(o.side, "value", o.side)).lower(),
                    "status": str(getattr(o.status, "value", o.status)).lower(),
                    "notional_usd": round(float(o.notional), 2) if o.notional is not None else None,
                    "qty": float(o.qty) if o.qty is not None else None,
                    "limit_price": round(float(o.limit_price), 2) if o.limit_price is not None else None,
                    "submitted_at": o.submitted_at.isoformat() if o.submitted_at else None,
                }
            )
        data = {
            "equity_usd": float(acct.equity),
            "day_pnl_usd": float(acct.equity) - float(acct.last_equity),
            "cash_usd": float(acct.cash),
            "positions": positions,
            "open_orders": open_orders,
        }
        _BROKER_CACHE["ts"] = now
        _BROKER_CACHE["data"] = data
        return data
    except Exception:
        return _BROKER_CACHE["data"]


def _cached_bars_for_trigger(symbol: str, timeframe: str, session: str, *, allow_fetch: bool) -> pd.DataFrame | None:
    """Cached best-effort bar loader for live trigger levels (never raises)."""
    if not allow_fetch or not (os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY")):
        return None
    key = (symbol, timeframe, session)
    now = time.monotonic()
    cached = _BARS_CACHE.get(key)
    if cached is not None and (now - cached[0]) < BARS_CACHE_TTL_S:
        return cached[1]
    try:
        from trader.data import load_bars
        from trader.live import DAILY_SEED_DAYS, SEED_DAYS

        lookback = DAILY_SEED_DAYS if timeframe == "1d" else SEED_DAYS
        frame = load_bars(symbol, timeframe, lookback, "alpaca", session=session)
    except Exception:
        frame = cached[1] if cached is not None else None
    _BARS_CACHE[key] = (now, frame)
    return frame


def _trigger_for_deployment(
    strategy: str,
    symbol: str,
    now_et: pd.Timestamp,
    *,
    is_open: bool,
    entry_price: float | None,
    allow_fetch: bool,
) -> TriggerSnapshot:
    spec = REGISTRY.get(strategy)
    bars = (
        _cached_bars_for_trigger(symbol, spec.timeframe, spec.session, allow_fetch=allow_fetch)
        if spec is not None
        else None
    )
    return describe_trigger(strategy, symbol, bars, now=now_et, is_open=is_open, entry_price=entry_price)


def _read_log_health(root: Path, today_local: str) -> dict[str, Any]:
    log_path = root / "logs" / "paper.log"
    if not log_path.exists():
        return {"errors_today": 0, "tail": [], "last_line": ""}
    lines = log_path.read_text(errors="replace").splitlines()
    errors_today = sum(
        1 for line in lines if line.startswith(today_local) and ("ERROR" in line or "Traceback" in line)
    )
    tail = lines[-25:]
    return {"errors_today": errors_today, "tail": tail, "last_line": tail[-1] if tail else ""}


def _task_heartbeats(root: Path) -> list[dict[str, Any]]:
    tasks = [
        ("AM Research — Intraday/23x5 (7:00 AM PT)", "task-trading-ideas-daily.log"),
        ("PM Research — Swing/Event (6:30 PM PT)", "task-trading-ideas-evening.log"),
        ("Midday Report (9:30 AM PT)", "task-trading-midday-report.log"),
        ("EOD Report (1:10 PM PT)", "task-trading-eod-report.log"),
    ]
    out = []
    for label, filename in tasks:
        p = root / "logs" / filename
        if not p.exists():
            out.append({"name": label, "last_run": None, "status": "never"})
            continue
        mtime = dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        tail = p.read_text(errors="replace")[-400:]
        m = re.search(r"exit=(\d+)", tail)
        status = "ok" if (m and m.group(1) == "0") else ("error" if m else "unknown")
        out.append({"name": label, "last_run": mtime, "status": status})
    return out


def _read_journal(root: Path, today_utc: str) -> dict[str, Any]:
    db_path = root / "journal.db"
    empty = {
        "equity_curve": [],
        "latest_equity": INITIAL_PAPER_EQUITY,
        "peak_equity": INITIAL_PAPER_EQUITY,
        "orders": [],
        "today_by_symbol": {},
        "daily_coverage": [],
        "feed_stats": {"events": 0, "missing": 0, "filled": 0, "unfilled": 0},
        "last_order_by_symbol": {},
        "slippage": {"count": 0, "mean_bps": None, "median_bps": None, "exceeds_assumed": False, "assumed_bps": 5.0},
    }
    if not db_path.exists():
        return empty
    conn = sqlite3.connect(db_path)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "equity" in tables:
            eq_rows = conn.execute(
                """
                SELECT substr(ts, 1, 10) AS d,
                       ROUND(MIN(equity_usd), 2),
                       ROUND(MAX(equity_usd), 2),
                       COUNT(*)
                FROM equity GROUP BY d ORDER BY d
                """
            ).fetchall()
            close_by_day = dict(
                conn.execute(
                    """
                    SELECT substr(ts, 1, 10) AS d, ROUND(equity_usd, 2)
                    FROM equity
                    WHERE rowid IN (SELECT MAX(rowid) FROM equity GROUP BY substr(ts, 1, 10))
                    """
                ).fetchall()
            )
            peak_row = conn.execute("SELECT MAX(equity_usd) FROM equity").fetchone()
            latest_row = conn.execute("SELECT equity_usd FROM equity ORDER BY ts DESC LIMIT 1").fetchone()
            empty["peak_equity"] = float(peak_row[0]) if peak_row and peak_row[0] is not None else INITIAL_PAPER_EQUITY
            empty["latest_equity"] = float(latest_row[0]) if latest_row else INITIAL_PAPER_EQUITY
            empty["equity_curve"] = [
                {
                    "date": d,
                    "close_equity": float(close_by_day.get(d, max_e)),
                    "pnl_usd": round(float(close_by_day.get(d, max_e)) - INITIAL_PAPER_EQUITY, 2),
                    "min_equity": float(min_e),
                    "max_equity": float(max_e),
                    "points": int(cnt),
                }
                for d, min_e, max_e, cnt in eq_rows
            ]

        if "events" in tables:
            ord_rows = conn.execute(
                """
                SELECT ts, symbol, strategy, side, notional_usd, allowed, reason, order_id
                FROM events WHERE side IS NOT NULL ORDER BY ts DESC LIMIT 40
                """
            ).fetchall()
            empty["orders"] = [
                {
                    "ts": ts,
                    "symbol": sym,
                    "strategy": strat,
                    "side": side,
                    "notional_usd": round(float(notional or 0.0), 2),
                    "allowed": bool(allowed),
                    "reason": reason or "",
                    "order_id": oid,
                }
                for ts, sym, strat, side, notional, allowed, reason, oid in ord_rows
            ]
            for o in empty["orders"]:
                empty["last_order_by_symbol"].setdefault(o["symbol"], o)

            today_rows = conn.execute(
                """
                SELECT symbol, COUNT(*), COALESCE(SUM(allowed = 0), 0),
                       COALESCE(SUM(CASE WHEN side='buy' AND order_id IS NOT NULL THEN 1 ELSE 0 END), 0),
                       COALESCE(SUM(CASE WHEN side='sell' AND order_id IS NOT NULL THEN 1 ELSE 0 END), 0)
                FROM events WHERE substr(ts, 1, 10) = ? GROUP BY symbol
                """,
                (today_utc,),
            ).fetchall()
            for sym, evals, blk, buys, sells in today_rows:
                empty["today_by_symbol"][sym] = {
                    "bars": int(evals),
                    "blocked": int(blk),
                    "buys": int(buys),
                    "sells": int(sells),
                    "gaps": 0,
                    "unfilled": 0,
                }

            cov_rows = conn.execute(
                """
                SELECT substr(ts, 1, 10) AS d,
                       COUNT(*) * 1.0 / COUNT(DISTINCT symbol) AS avg_bars,
                       COALESCE(SUM(CASE WHEN order_id IS NOT NULL THEN 1 ELSE 0 END), 0) AS orders,
                       COALESCE(SUM(allowed = 0), 0) AS blocked
                FROM events GROUP BY d ORDER BY d DESC LIMIT 15
                """
            ).fetchall()
            empty["daily_coverage"] = [
                {
                    "date": d,
                    "avg_bars": round(float(avg_b), 1),
                    "pct": round(min(100.0, 100.0 * float(avg_b) / 78.0), 1),
                    "orders": int(ords),
                    "blocked": int(blk),
                }
                for d, avg_b, ords, blk in reversed(cov_rows)
            ]

        if "feed" in tables:
            agg = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(missing),0), COALESCE(SUM(filled),0) FROM feed"
            ).fetchone()
            empty["feed_stats"] = {
                "events": int(agg[0]),
                "missing": int(agg[1]),
                "filled": int(agg[2]),
                "unfilled": int(agg[1] - agg[2]),
            }
            for sym, cnt, unfill in conn.execute(
                """
                SELECT symbol, COUNT(*), COALESCE(SUM(missing - filled), 0)
                FROM feed WHERE substr(ts, 1, 10) = ? GROUP BY symbol
                """,
                (today_utc,),
            ).fetchall():
                slot = empty["today_by_symbol"].setdefault(
                    sym, {"bars": 0, "blocked": 0, "buys": 0, "sells": 0, "gaps": 0, "unfilled": 0}
                )
                slot["gaps"] = int(cnt)
                slot["unfilled"] = int(unfill)

        if "fills" in tables:
            fill_rows = conn.execute(
                """
                SELECT slip_vs_open_bps, slip_vs_signal_bps
                FROM fills WHERE fill_price IS NOT NULL
                """
            ).fetchall()
            vals = [float(o if o is not None else s) for o, s in fill_rows if o is not None or s is not None]
            summary = summarize_slippage(vals)
            if summary is not None:
                empty["slippage"] = {
                    "count": summary.count,
                    "mean_bps": summary.mean_bps,
                    "median_bps": summary.median_bps,
                    "std_bps": summary.std_bps,
                    "ci95_bps": summary.ci95_bps,
                    "assumed_bps": summary.assumed_bps,
                    "exceeds_assumed": summary.exceeds_assumed,
                }
    finally:
        conn.close()
    return empty


def _read_verification_health(root: Path) -> dict[str, Any]:
    """Read hash-locked rails status and verifier trial/holdout-touch state (never raises)."""
    rails_info: dict[str, Any] = {"status": "missing", "hash": None}
    rp = root / RAILS_PATH
    hp = root / RAILS_HASH_PATH
    if rp.exists():
        try:
            r = load_rails(rp, hp, verify=True)
            rails_info = {
                "status": "ok",
                "hash": rails_hash(rp)[:12],
                "paper_only": r.paper_only,
                "max_position_usd": r.max_position_usd,
                "max_daily_loss_usd": r.max_daily_loss_usd,
                "max_drawdown_usd": r.max_drawdown_usd,
            }
        except RailsTampered as err:
            rails_info = {"status": "tampered", "hash": rails_hash(rp)[:12], "error": str(err)}
        except Exception as err:
            rails_info = {"status": "error", "hash": None, "error": str(err)}

    verifier_info: dict[str, Any] = {"status": "missing"}
    vp = root / VERIFIER_RULES_PATH
    if vp.exists():
        try:
            rules = load_verifier_rules(vp)
            ledger = TrialLedger(root / TRIAL_LEDGER_PATH)
            counts = ledger.trial_count(rules, ideas_path=root / IDEAS_FILE)
            t30, tever = ledger.holdout_touches()
            verifier_info = {
                "status": "ok",
                "holdout_start": str(rules["holdout_start"]),
                "total_trials": counts["total"],
                "ledger_trials": counts["ledger"],
                "ideas_trials": counts["ideas"],
                "holdout_touches_30d": t30,
                "holdout_touches_limit": int(rules["holdout_touches_per_30d"]),
                "holdout_touches_ever": tever,
            }
        except Exception as err:
            verifier_info = {"status": "error", "error": str(err)}

    crash_snap = load_crash_snapshot(root / CRASH_MONITOR_FILE, max_age_days=None)
    if crash_snap is not None:
        crash_info: dict[str, Any] = {
            "status": "ok",
            "as_of": crash_snap.as_of,
            "generated_at": crash_snap.generated_at,
            "score": crash_snap.score,
            "level": crash_snap.level,
            "exposure_multiplier": crash_snap.exposure_multiplier,
            "signals": [asdict(s) for s in crash_snap.signals],
        }
        if crash_snap.vix_term is not None:
            crash_info["vix_term"] = crash_snap.vix_term
        if crash_snap.cftc_positioning:
            crash_info["cftc_positioning"] = list(crash_snap.cftc_positioning)
        if crash_snap.macro_context:
            crash_info["macro_context"] = list(crash_snap.macro_context)
    else:
        crash_info = {"status": "missing"}

    return {"rails": rails_info, "verifier": verifier_info, "crash_monitor": crash_info}


def _idea_charts(root: Path, idea_id: str, note: str) -> list[str]:
    found: list[str] = []
    # Match equity curve charts by strategy name mentioned in note or registered strategies
    charts_dir = root / "reports" / "charts"
    if charts_dir.is_dir():
        for name in REGISTRY:
            if name in note:
                for p in sorted(charts_dir.glob(f"{name}-*.png")):
                    found.append(f"/charts/backtest/{p.name}")
    rule_chart = root / "ideas_charts" / f"{idea_id}.png"
    if rule_chart.exists():
        found.append(f"/charts/rule/{rule_chart.name}")
    return found


def build_snapshot(root: Path, *, fetch_broker: bool = True) -> dict[str, Any]:
    """Assemble the complete dashboard payload from disk + optional cached broker snapshot."""
    now_et = pd.Timestamp.now(tz=MARKET_TZ)
    today_local = dt.date.today().isoformat()
    today_utc = dt.datetime.now(dt.timezone.utc).date().isoformat()

    deployments = load_deployments(root / DEPLOYMENTS_FILE)
    deployed_sessions = {REGISTRY[d.strategy].session for d in deployments if d.strategy in REGISTRY} or {"rth"}
    market_phase = session_phase(now_et)
    wait_s = seconds_until_active(now_et, deployed_sessions)
    market_open = wait_s == 0.0
    pid = _runner_pid()
    kill_switch = (root / "KILL").exists()
    log_health = _read_log_health(root, today_local)
    journal = _read_journal(root, today_utc)
    broker = _fetch_broker_state() if fetch_broker else None

    equity = broker["equity_usd"] if broker else journal["latest_equity"]
    peak = max(journal["peak_equity"], equity)
    drawdown = max(0.0, peak - equity)
    net_pnl = equity - INITIAL_PAPER_EQUITY
    day_pnl_usd = broker["day_pnl_usd"] if broker else 0.0

    max_pos_cap = float(os.getenv("MAX_POSITION_USD", "1000"))
    deployed_capital = sum(d.size * max_pos_cap for d in deployments if not d.is_shadow)
    net_pnl_on_deployed_pct = (100.0 * net_pnl / deployed_capital) if deployed_capital > 0 else 0.0

    catalysts = load_catalysts(root / CATALYSTS_FILE)
    dep_by_symbol = {}
    for d in deployments:
        for sym in d.symbols:
            dep_by_symbol[sym] = d.strategy
    for c in catalysts:
        if c.status in ("approved", "active"):
            dep_by_symbol.setdefault(c.instrument, f"catalyst:{c.id}")
    broker_positions = broker["positions"] if broker else {}
    broker_open_orders = broker.get("open_orders", []) if broker else []

    open_positions = [
        {
            "symbol": sym,
            "strategy": dep_by_symbol.get(sym, "unmanaged"),
            "qty": round(float(p["qty"]), 6),
            "avg_entry_price": round(float(p.get("avg_entry_price", 0.0)), 2),
            "current_price": round(float(p.get("current_price", 0.0)), 2),
            "market_value": round(float(p["market_value"]), 2),
            "unrealized_pl": round(float(p["unrealized_pl"]), 2),
            "unrealized_plpc": round(float(p.get("unrealized_plpc", 0.0)), 2),
        }
        for sym, p in sorted(broker_positions.items(), key=lambda kv: abs(kv[1]["market_value"]), reverse=True)
    ]
    open_orders = [
        {**o, "strategy": dep_by_symbol.get(o["symbol"], "unmanaged")}
        for o in broker_open_orders
    ]
    pending_by_symbol: dict[str, dict[str, Any]] = {}
    for o in open_orders:
        pending_by_symbol.setdefault(o["symbol"], o)
    positions_value = sum(p["market_value"] for p in open_positions)
    open_pnl_usd = sum(p["unrealized_pl"] for p in open_positions)

    trigger_by_symbol: dict[str, TriggerSnapshot] = {}
    dep_rows = []
    for d in deployments:
        spec = REGISTRY.get(d.strategy)
        today_sym = journal["today_by_symbol"].get(
            d.symbol, {"bars": 0, "blocked": 0, "buys": 0, "sells": 0, "gaps": 0, "unfilled": 0}
        )
        pos = broker_positions.get(d.symbol) if broker else None
        is_open = pos is not None and abs(float(pos["market_value"])) >= 1.0
        entry_px = round(float(pos.get("avg_entry_price", 0.0)), 2) if pos else None
        trig = _trigger_for_deployment(
            d.strategy,
            d.symbol,
            now_et,
            is_open=is_open,
            entry_price=entry_px,
            allow_fetch=fetch_broker,
        )
        trigger_by_symbol[d.symbol] = trig
        last_px = round(float(pos.get("current_price", 0.0)), 2) if pos else (
            round(trig.current_price, 2) if trig.current_price is not None else None
        )
        dep_rows.append(
            {
                "strategy": d.strategy,
                "symbol": d.symbol,
                "short_symbol": d.short_symbol,
                "size": d.size,
                "mode": d.mode,
                "allocation_usd": 0.0 if d.is_shadow else round(d.size * max_pos_cap, 2),
                "timeframe": spec.timeframe if spec else "?",
                "session": spec.session if spec else "rth",
                "edge": spec.edge if spec else "",
                "position_usd": round(float(pos["market_value"]), 2) if pos else (0.0 if broker else None),
                "position_qty": round(float(pos["qty"]), 6) if pos else (0.0 if broker else None),
                "avg_entry_price": entry_px,
                "current_price": last_px,
                "unrealized_pl": round(float(pos["unrealized_pl"]), 2) if pos else (0.0 if broker else None),
                "unrealized_plpc": round(float(pos.get("unrealized_plpc", 0.0)), 2) if pos else (0.0 if broker else None),
                "trigger_state": trig.state,
                "trigger_detail": f"SHADOW, no new entries: {trig.detail}" if d.is_shadow else trig.detail,
                "pending_order": pending_by_symbol.get(d.symbol),
                "bars_today": today_sym["bars"],
                "blocked_today": today_sym["blocked"],
                "buys_today": today_sym["buys"],
                "sells_today": today_sym["sells"],
                "gaps_today": today_sym["gaps"],
                "unfilled_today": today_sym["unfilled"],
                "last_order": journal["last_order_by_symbol"].get(d.symbol),
            }
        )

    for p in open_positions:
        trig = trigger_by_symbol.get(p["symbol"])
        p["exit_rule"] = trig.detail if trig is not None else "unmanaged position"

    ideas = ranked(load_ideas(root / IDEAS_FILE))
    status_counts: dict[str, int] = {}
    idea_rows = []
    for idea in ideas:
        status_counts[idea.status] = status_counts.get(idea.status, 0) + 1
        idea_rows.append(
            {
                "id": idea.id,
                "created": idea.created,
                "title": idea.title,
                "status": idea.status,
                "score": round(score(idea.grades), 1),
                "grades": idea.grades,
                "symbols": list(idea.symbols),
                "source": idea.source,
                "edge": idea.edge,
                "rules": idea.rules,
                "rationale": idea.rationale,
                "note": idea.note,
                "charts": _idea_charts(root, idea.id, idea.note),
            }
        )

    catalyst_counts: dict[str, int] = {}
    catalyst_rows = []
    for c in catalysts:
        catalyst_counts[c.status] = catalyst_counts.get(c.status, 0) + 1
        catalyst_rows.append(asdict(c))

    # Plain-English headline
    live_n = len(open_positions)
    watching_n = sum(1 for d in dep_rows if d["trigger_state"] != "LIVE")
    if kill_switch:
        headline = "KILL SWITCH ACTIVE — new entries blocked; exits remain enabled."
    elif pid is None:
        headline = "Paper runner is DOWN — restart it from Health panel."
    elif market_open:
        pos_part = f"{live_n} live trade{'s' if live_n != 1 else ''} (open P&L ${open_pnl_usd:+,.2f})" if live_n else "0 live trades (100% cash)"
        headline = f"{pos_part} · Day P&L ${day_pnl_usd:+,.2f} · {watching_n} armed & watching · {log_health['errors_today']} errors today."
    else:
        hrs = wait_s / 3600.0
        pos_part = f"{live_n} open ({open_pnl_usd:+,.2f})" if live_n else "100% cash"
        headline = f"Market {market_phase} ({hrs:.1f}h to open) · {pos_part} · {len(dep_rows)} armed paper strategies."

    return {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "headline": headline,
        "market_phase": market_phase,
        "market_open": market_open,
        "sleep_hours": round(wait_s / 3600.0, 2),
        "runner_alive": pid is not None,
        "runner_pid": pid,
        "kill_switch": kill_switch,
        "broker_connected": broker is not None,
        "account": {
            "equity_usd": round(equity, 2),
            "cash_usd": round(float(broker["cash_usd"]), 2) if broker else None,
            "positions_value_usd": round(positions_value, 2) if broker else None,
            "open_pnl_usd": round(open_pnl_usd, 2) if broker else None,
            "net_pnl_usd": round(net_pnl, 2),
            "day_pnl_usd": round(day_pnl_usd, 2),
            "drawdown_usd": round(drawdown, 2),
            "deployed_cap_usd": round(deployed_capital, 2),
            "net_pnl_on_deployed_pct": round(net_pnl_on_deployed_pct, 2),
        },
        "positions": open_positions,
        "open_orders": open_orders,
        "deployments": dep_rows,
        "registered_strategies": sorted(name for name, spec in REGISTRY.items() if not spec.signed),
        "equity_curve": journal["equity_curve"],
        "daily_coverage": journal["daily_coverage"],
        "orders": journal["orders"],
        "slippage": journal["slippage"],
        "verification": _read_verification_health(root),
        "feed_stats": journal["feed_stats"],
        "log_health": log_health,
        "tasks": _task_heartbeats(root),
        "ideas": idea_rows,
        "idea_counts": status_counts,
        "catalysts": catalyst_rows,
        "catalyst_counts": catalyst_counts,
    }


def dispatch(
    root: Path,
    method: str,
    raw_path: str,
    raw_body: bytes = b"",
    *,
    fetch_broker: bool = True,
) -> tuple[int, str, bytes]:
    """Pure HTTP router returning (status_code, content_type, body_bytes)."""
    path = urlparse(raw_path).path
    chart_roots = {
        "backtest": (root / "reports" / "charts").resolve(),
        "ideas": (root / "reports" / "ideas").resolve(),
        "rule": (root / "ideas_charts").resolve(),
    }

    def json_resp(payload: dict[str, Any], status: int = HTTPStatus.OK) -> tuple[int, str, bytes]:
        return int(status), "application/json; charset=utf-8", json.dumps(payload).encode("utf-8")

    if method == "GET":
        if path in ("/", "/index.html"):
            return int(HTTPStatus.OK), "text/html; charset=utf-8", UI_FILE.read_bytes()
        if path == "/api/status":
            return json_resp(build_snapshot(root, fetch_broker=fetch_broker))
        if path.startswith("/charts/"):
            parts = path.strip("/").split("/")
            if len(parts) == 3 and parts[1] in chart_roots and parts[2].endswith(".png"):
                base = chart_roots[parts[1]]
                target = (base / parts[2]).resolve()
                if target.is_relative_to(base) and target.is_file():
                    return int(HTTPStatus.OK), "image/png", target.read_bytes()
            return json_resp({"error": "chart not found"}, HTTPStatus.NOT_FOUND)
        return json_resp({"error": "not found"}, HTTPStatus.NOT_FOUND)

    if method == "POST":
        try:
            body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            if path == "/api/kill-switch":
                kill_file = root / "KILL"
                if body.get("enabled"):
                    kill_file.touch()
                elif kill_file.exists():
                    kill_file.unlink()
                return json_resp({"ok": True, "kill_switch": kill_file.exists()})

            if path == "/api/ideas/reject":
                idea_id = str(body["id"])
                note = str(body.get("note", "rejected via dashboard"))
                ideas = load_ideas(root / IDEAS_FILE)
                updated = set_status(ideas, idea_id, "rejected", note)
                save_ideas(root / IDEAS_FILE, updated)
                sync_rejected_log(updated, root / REJECTED_LOG_FILE)
                return json_resp({"ok": True, "id": idea_id, "status": "rejected"})

            if path == "/api/ideas/deploy":
                idea_id = str(body["id"])
                strategy = str(body["strategy"])
                symbol = str(body["symbol"]).upper()
                short_symbol = str(body["short_symbol"]).upper() if body.get("short_symbol") else None
                size = float(body["size"])
                if strategy not in REGISTRY:
                    raise DeployError(f"unknown strategy {strategy!r}")
                if REGISTRY[strategy].signed and not short_symbol:
                    raise DeployError(f"{strategy} is a signed pair strategy; provide short_symbol (e.g. TSLQ, PSQ, SH)")
                if not REGISTRY[strategy].signed and short_symbol:
                    raise DeployError(f"{strategy} is long-only; omit short_symbol")
                require_gate(strategy, symbol, str(body.get("owner_override", "")), root)
                deps = load_deployments(root / DEPLOYMENTS_FILE)
                deps = add_deployment(deps, Deployment(strategy, symbol, size, short_symbol), set(REGISTRY))
                save_deployments(root / DEPLOYMENTS_FILE, deps)
                ideas = load_ideas(root / IDEAS_FILE)
                cur = next((i for i in ideas if i.id == idea_id), None)
                if cur is not None:
                    if cur.status == "backtested":
                        ideas = set_status(ideas, idea_id, "approved", cur.note)
                    if cur.status in ("backtested", "approved"):
                        ideas = set_status(ideas, idea_id, "paper", cur.note)
                        save_ideas(root / IDEAS_FILE, ideas)
                restarted, msg = _restart_runner()
                return json_resp({"ok": True, "restarted": restarted, "message": msg})

            if path == "/api/catalysts/status":
                cat_id = str(body["id"])
                status = str(body["status"])
                note = str(body.get("note", ""))
                cats = load_catalysts(root / CATALYSTS_FILE)
                save_catalysts(root / CATALYSTS_FILE, set_catalyst_status(cats, cat_id, status, note))
                restarted, msg = _restart_runner() if status == "approved" else (False, "")
                return json_resp({"ok": True, "id": cat_id, "status": status, "restarted": restarted, "message": msg})

            if path == "/api/deployments/remove":
                symbol = str(body["symbol"]).upper()
                deps = load_deployments(root / DEPLOYMENTS_FILE)
                save_deployments(root / DEPLOYMENTS_FILE, remove_deployment(deps, symbol))
                restarted, msg = _restart_runner()
                return json_resp({"ok": True, "symbol": symbol, "restarted": restarted, "message": msg})

            if path == "/api/runner/restart":
                ok, msg = _restart_runner()
                return json_resp({"ok": ok, "message": msg}, HTTPStatus.OK if ok else HTTPStatus.INTERNAL_SERVER_ERROR)

            return json_resp({"error": "unknown action"}, HTTPStatus.NOT_FOUND)
        except (KeyError, ValueError, IdeaError, DeployError, CatalystError) as error:
            return json_resp({"ok": False, "error": str(error)}, HTTPStatus.BAD_REQUEST)

    return json_resp({"error": "method not allowed"}, HTTPStatus.METHOD_NOT_ALLOWED)


def make_handler(root: Path, *, fetch_broker: bool = True):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # keep LaunchAgent logs clean

        def _respond(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            # Every POST changes state, so LAN clients are read-only.
            if method == "POST" and not is_trusted_client(self.client_address[0]):
                status, ctype = HTTPStatus.FORBIDDEN, "application/json; charset=utf-8"
                payload = json.dumps({"ok": False, "error": "tailnet_only"}).encode()
            else:
                status, ctype, payload = dispatch(root, method, self.path, raw, fetch_broker=fetch_broker)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            if ctype.startswith("application/json"):
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:  # noqa: N802
            self._respond("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._respond("POST")

    return Handler


class _ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def run_dashboard(root: Path = Path("."), host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    server = _ReusableHTTPServer((host, port), make_handler(root.resolve()))
    print(f"trading-agent dashboard listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
