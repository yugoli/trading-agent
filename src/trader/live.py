"""Paper-trading runner: one Alpaca minute-bar stream feeding every deployed strategy.

PAPER ONLY. The trading client is constructed with paper=True and there is no flag to
change that; going live is a deliberate code change made by the account owner.

Stop new entries at any time by creating a file named KILL in the working directory.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
from requests import RequestException

from trader.bars import COLUMNS, MARKET_TZ, completed_bars, timeframe_delta
from trader.catalysts import (
    CATALYSTS_FILE,
    Catalyst,
    evaluate_catalyst,
    load_catalysts,
    save_catalysts,
    set_catalyst_status,
)
from trader.crash_monitor import current_exposure_multiplier, load_snapshot as load_crash_snapshot
from trader.data import SESSION_END, SESSION_START, _resolve_alpaca_feed, load_bars
from trader.deploy import Deployment
from trader.feed import ingest
from trader.journal import Journal
from trader.microstructure import Gauges, compute_gauges, entry_limit, load_micro_rules, spread_cap
from trader.net import harden
from trader.rails import check_account_config, check_broker_login, load_rails, resolve_limits
from trader.report import UNIVERSES
from trader.risk import Decision, OrderIntent, RiskLimits, RiskState, check, plan_order
from trader.sessions import in_session, is_rth, seconds_until_active, seconds_until_pause, session_phase
from trader.strategies._calendar import rth_close_time
from trader.slippage import reconcile_fills, summarize as summarize_slippage
from trader.status import AccountStatus, DeploymentStatus, Fill, day_pnl, render_report
from trader.strategy import REGISTRY, target_positions
from trader.triggers import describe_trigger

log = logging.getLogger("trader.live")

KILL_FILE = Path("KILL")
REPORTS_DIR = Path("reports")
SEED_DAYS = 5
DAILY_SEED_DAYS = 400  # ~270 trading days so 200-day SMA strategies warm up cleanly in live paper
BACKFILL_DAYS = 1  # a gap is always inside today's session
# A connected socket that delivers no bars for this long is treated as dead and reopened.
STREAM_DATA_TIMEOUT_S = 300.0
STREAM_OPEN_BUFFER_MIN = 5  # connect 5 minutes before session open
STREAM_CLOSE_BUFFER_MIN = 5  # disconnect 5 minutes after session close
EXTENDED_LIMIT_COLLAR_BPS = 30.0  # +/-0.30% protective limit collar for extended/overnight fills
CLOSE_CHECK_MINUTES = (3.0, 1.5)  # before the close: exit check for daily sleeves the feed never triggered, plus one retry
GAUGE_SEED_DAYS = 32  # calendar days of 1m bars behind the 20-session gauge baselines
RTH_LIMIT_COLLAR_BPS = 10.0  # +/-0.10% collar around NBBO mid for RTH limit-routed strategies (CEFs/small-caps)

# CEFs and ETFs get the wider gauge spread cap; everything else is held to the liquid-stock cap.
FUND_SYMBOLS = frozenset(s for u in ("core", "sectors", "macro", "small_etf", "all_cef") for s in UNIVERSES[u])


@dataclass(frozen=True)
class QuoteSnapshot:
    bid: float
    ask: float
    mid: float
    spread_bps: float


def compute_quote_snapshot(bid: float, ask: float) -> QuoteSnapshot | None:
    """Validate a live NBBO quote and compute mid price + bid-ask spread in bps."""
    if bid <= 0 or ask <= 0 or ask < bid:
        return None
    mid = 0.5 * (bid + ask)
    spread_bps = (ask - bid) / mid * 10_000.0
    return QuoteSnapshot(bid=bid, ask=ask, mid=mid, spread_bps=round(spread_bps, 2))


def check_spread_gate(
    side: str,
    quote: QuoteSnapshot | None,
    max_spread_bps: float | None,
) -> tuple[bool, str]:
    """Block wide-spread entries; exits are never blocked so positions cannot be trapped."""
    if side == "sell" or max_spread_bps is None:
        return True, "ok"
    if quote is None:
        return False, "missing NBBO quote for spread gate"
    if quote.spread_bps > max_spread_bps:
        return False, f"NBBO spread {quote.spread_bps:.1f} bps > max {max_spread_bps:g} bps"
    return True, f"spread {quote.spread_bps:.1f} bps ok"


def build_rth_limit_params(
    side: str,
    notional_usd: float,
    quote: QuoteSnapshot | None,
    ref_price: float,
    position_qty: float = 0.0,
    collar_bps: float = RTH_LIMIT_COLLAR_BPS,
) -> tuple[float, float]:
    """Compute (qty, limit_price) for collared RTH limit orders (CEFs / small-caps).

    Uses live NBBO midpoint when available, else bar close `ref_price`, with a tight protective
    collar so small-account orders never sweep a thin book.
    """
    anchor = quote.mid if quote is not None else ref_price
    if anchor <= 0:
        raise ValueError(f"anchor price must be positive, got {anchor}")
    mult = 1.0 + collar_bps / 10_000.0 if side == "buy" else 1.0 - collar_bps / 10_000.0
    limit_price = round(anchor * mult, 2)
    if side == "sell":
        qty = float(int(position_qty)) if position_qty >= 1.0 else round(position_qty, 4)
    else:
        qty = float(int(notional_usd // limit_price))
    if qty <= 0:
        raise ValueError(f"order notional ${notional_usd:.2f} too small for 1 whole share at ${limit_price:.2f}")
    return qty, limit_price


def with_closing_minute(one_min: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Add a flat zero-volume minute 6 minutes before today's close, so today's daily bar counts as complete.

    Daily rules normally wait for a print at/after that minute; a thin fund may not have one.
    """
    close = rth_close_time(now)
    stamp = now.normalize() + pd.Timedelta(hours=close.hour, minutes=close.minute) - pd.Timedelta("6min")
    if one_min.empty or one_min.index[-1] >= stamp:
        return one_min
    last = float(one_min["Close"].iloc[-1])
    row = pd.DataFrame([[last, last, last, last, 0.0]], columns=list(COLUMNS), index=[stamp])
    return pd.concat([one_min[list(COLUMNS)], row])


def merge_daily_history(history: pd.DataFrame, recent: pd.DataFrame) -> pd.DataFrame:
    """Prepend prior daily bars before live-aggregated daily bars so long-lookback indicators (e.g. SMA200) warm up."""
    if history.empty:
        return recent
    hist = history[list(COLUMNS)].copy()
    hist.index = hist.index.tz_convert(MARKET_TZ).normalize()
    hist = hist[~hist.index.duplicated(keep="last")]
    if recent.empty:
        return hist
    cutoff = recent.index[0].tz_convert(MARKET_TZ).normalize()
    older = hist[hist.index < cutoff]
    if older.empty:
        return recent
    return pd.concat([older, recent[list(COLUMNS)]]).sort_index()


def is_prior_day_daily_bar(timeframe: str, bar_ts: pd.Timestamp, now: pd.Timestamp) -> bool:
    """True when a 1d strategy's latest completed bar is from a prior session (before today's close)."""
    return timeframe == "1d" and bar_ts.tz_convert(MARKET_TZ).date() < now.tz_convert(MARKET_TZ).date()


def bar_closed_at(
    timeframe: str,
    bar_ts: pd.Timestamp,
    latest_minute_ts: pd.Timestamp | None = None,
) -> pd.Timestamp:
    """Timestamp when the bar that triggered `step()` actually closed.

    For 1d strategies on quiet IEX symbols, the first 1m bar at/after 15:54 ET may arrive
    a few minutes past 15:55 ET (e.g. 15:57 -> 15:58 ET). Anchor freshness to that completing
    1m bar so fresh prints aren't falsely rejected as stale, while genuinely delayed bars still are.
    """
    if timeframe == "1d":
        nominal = bar_ts + pd.Timedelta(hours=15, minutes=55)
        if latest_minute_ts is not None:
            latest_et = latest_minute_ts.tz_convert(MARKET_TZ)
            if latest_et.date() == bar_ts.tz_convert(MARKET_TZ).date():
                return max(nominal, latest_et + pd.Timedelta("1min"))
        return nominal
    return bar_ts + timeframe_delta(timeframe)


def seconds_until_session(now: pd.Timestamp) -> float:
    """Return 0.0 during the active RTH stream window (09:25-16:05 ET on trading days),
    otherwise seconds until the next RTH window opens."""
    return seconds_until_active(now, ("rth",), buffer_min=STREAM_OPEN_BUFFER_MIN)


def seconds_until_session_close(now: pd.Timestamp) -> float:
    """Seconds remaining until today's 16:05 ET RTH stream cutoff (0.0 if already past)."""
    return seconds_until_pause(now, ("rth",), buffer_min=STREAM_CLOSE_BUFFER_MIN)


def build_extended_limit_params(
    side: str,
    notional_usd: float,
    ref_price: float,
    position_qty: float = 0.0,
    collar_bps: float = EXTENDED_LIMIT_COLLAR_BPS,
) -> tuple[float, float]:
    """Compute (qty, limit_price) for an extended-hours or 23/5 overnight limit order.

    Alpaca forbids market orders outside RTH and requires limit orders (whole-share qty on
    overnight/extended venues). A tight collar prevents paying thin-book spikes.
    """
    if ref_price <= 0:
        raise ValueError(f"ref_price must be positive, got {ref_price}")
    mult = 1.0 + collar_bps / 10_000.0 if side == "buy" else 1.0 - collar_bps / 10_000.0
    limit_price = round(ref_price * mult, 2)
    if side == "sell":
        qty = float(int(position_qty)) if position_qty >= 1.0 else round(position_qty, 4)
    else:
        qty = float(int(notional_usd // ref_price))
    if qty <= 0:
        raise ValueError(f"order notional ${notional_usd:.2f} too small for 1 whole share at ${ref_price:.2f}")
    return qty, limit_price


def limits_from_env() -> RiskLimits:
    try:
        return RiskLimits(
            max_position_usd=float(os.environ["MAX_POSITION_USD"]),
            max_daily_loss_usd=float(os.environ["MAX_DAILY_LOSS_USD"]),
            max_orders_per_day=int(os.environ["MAX_ORDERS_PER_DAY"]),
            max_bar_age_s=float(os.environ["MAX_BAR_AGE_S"]),
            max_drawdown_usd=float(os.environ["MAX_DRAWDOWN_USD"]),
        )
    except KeyError as missing:
        raise ValueError(f"missing required setting {missing}; copy .env.example to .env") from missing


def _require_keys() -> tuple[str, str]:
    key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        raise ValueError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in .env (paper keys)")
    return key, secret


def _paper_client():
    from alpaca.trading.client import TradingClient

    key, secret = _require_keys()
    return harden(TradingClient(key, secret, paper=True))


def _open_position(client, symbol: str):
    from alpaca.common.exceptions import APIError

    try:
        return client.get_open_position(symbol)
    except APIError:  # Alpaca answers 404 when there is no open position
        return None


def _is_overnight_tradable(client, symbol: str) -> bool:
    """Check Alpaca Assets API `overnight_tradable` flag before submitting overnight orders."""
    try:
        asset = client.get_asset(symbol)
        return bool(getattr(asset, "overnight_tradable", False))
    except Exception as error:
        log.warning("could not check overnight_tradable for %s: %r", symbol, error)
        return False


def _latest_nbbo_quote(data_client, symbol: str) -> QuoteSnapshot | None:
    """Fetch live NBBO bid/ask quote via Alpaca StockHistoricalDataClient (returns None on failure)."""
    if data_client is None:
        return None
    try:
        from alpaca.data.requests import StockLatestQuoteRequest

        raw = data_client.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=symbol))
        q = raw.get(symbol) if isinstance(raw, dict) else raw
        if q is None:
            return None
        bid = float(getattr(q, "bid_price", 0.0) or 0.0)
        ask = float(getattr(q, "ask_price", 0.0) or 0.0)
        return compute_quote_snapshot(bid, ask)
    except Exception as error:
        log.warning("could not fetch NBBO quote for %s: %r", symbol, error)
        return None


def _submit(
    client,
    intent: OrderIntent,
    *,
    extended: bool = False,
    limit_order: bool = False,
    quote: QuoteSnapshot | None = None,
    ref_price: float = 0.0,
    position_qty: float = 0.0,
    entry_collar_bps: float | None = None,
) -> str:
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest

    if entry_collar_bps is not None and intent.side == "buy" and quote is not None and not (extended or limit_order):
        qty, limit_price = entry_limit(intent.notional_usd, quote.mid, entry_collar_bps)
        request = LimitOrderRequest(
            symbol=intent.symbol, qty=qty, limit_price=limit_price, side=OrderSide.BUY, time_in_force=TimeInForce.DAY
        )
        return str(client.submit_order(order_data=request).id)

    if extended:
        qty, limit_price = build_extended_limit_params(intent.side, intent.notional_usd, ref_price, position_qty)
        request = LimitOrderRequest(
            symbol=intent.symbol,
            qty=qty,
            limit_price=limit_price,
            side=OrderSide.BUY if intent.side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            extended_hours=True,
        )
        return str(client.submit_order(order_data=request).id)

    if limit_order:
        qty, limit_price = build_rth_limit_params(intent.side, intent.notional_usd, quote, ref_price, position_qty)
        request = LimitOrderRequest(
            symbol=intent.symbol,
            qty=qty,
            limit_price=limit_price,
            side=OrderSide.BUY if intent.side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            extended_hours=False,
        )
        return str(client.submit_order(order_data=request).id)

    if intent.side == "sell":
        return str(client.close_position(intent.symbol).id)
    request = MarketOrderRequest(
        symbol=intent.symbol, notional=intent.notional_usd, side=OrderSide.BUY, time_in_force=TimeInForce.DAY
    )
    return str(client.submit_order(order_data=request).id)


def _resolve_startup_limits() -> tuple[RiskLimits, object]:
    """Verify hash-locked rails and combine with optional `.env` overrides (strictest cap wins)."""
    rails = load_rails(verify=True)
    try:
        env_limits: RiskLimits | None = limits_from_env()
    except ValueError:
        env_limits = None
    limits, warnings = resolve_limits(rails, env_limits)
    for msg in warnings:
        log.warning("rails: %s", msg)
    return limits, rails


def run_paper(deployments: tuple[Deployment, ...]) -> None:
    from alpaca.common.exceptions import APIError
    from alpaca.data.enums import DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.live import StockDataStream

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    live_catalysts = tuple(c for c in load_catalysts(CATALYSTS_FILE) if c.status in ("approved", "active"))
    if not deployments and not live_catalysts:
        raise ValueError("nothing deployed or approved; add a deployment or approve a catalyst first")
    key, secret = _require_keys()
    limits, rails = _resolve_startup_limits()
    mode = check_account_config(rails)
    client = _paper_client()
    stock_data_client = harden(StockHistoricalDataClient(key, secret))
    acct = client.get_account()
    check_broker_login(
        mode,
        rails,
        account_number=str(getattr(acct, "account_number", "")),
        base_url=str(getattr(client, "_base_url", "")),
    )
    log.info("account guard OK: mode=%s account=%s", mode, getattr(acct, "account_number", "?"))
    journal = Journal()

    by_symbol = {d.symbol: d for d in deployments}
    deployed_all_symbols = {sym for d in deployments for sym in d.symbols}
    catalyst_by_symbol: dict[str, Catalyst] = {}
    for c in live_catalysts:
        if c.instrument in deployed_all_symbols:
            log.warning("skipping catalyst %s on %s: symbol already traded by a deployed strategy", c.id, c.instrument)
            continue
        if c.instrument in catalyst_by_symbol:
            log.warning("skipping catalyst %s on %s: already armed by %s", c.id, c.instrument, catalyst_by_symbol[c.instrument].id)
            continue
        catalyst_by_symbol[c.instrument] = c

    deployed_sessions = {REGISTRY[d.strategy].session for d in deployments}
    if catalyst_by_symbol:
        deployed_sessions.add("rth")
    stream_session = "23x5" if "23x5" in deployed_sessions else ("extended" if "extended" in deployed_sessions else "rth")
    stream_feed = _resolve_alpaca_feed("auto", stream_session)
    minutes: dict[str, pd.DataFrame] = {
        d.symbol: load_bars(d.symbol, "1m", SEED_DAYS, "alpaca", session=REGISTRY[d.strategy].session)
        for d in deployments
    }
    daily_history: dict[str, pd.DataFrame] = {
        d.symbol: load_bars(d.symbol, "1d", DAILY_SEED_DAYS, "alpaca")
        for d in deployments
        if REGISTRY[d.strategy].timeframe == "1d"
    }
    for sym in catalyst_by_symbol:
        minutes[sym] = load_bars(sym, "1m", SEED_DAYS, "alpaca", session="rth")
    all_stream_symbols = sorted(set(by_symbol) | set(catalyst_by_symbol))
    last_bar: dict[str, pd.Timestamp | None] = {sym: None for sym in all_stream_symbols}
    for d in deployments:
        spec = REGISTRY[d.strategy]
        pair_label = f"{d.symbol}/{d.short_symbol}" if d.short_symbol else d.symbol
        hist_note = f", {len(daily_history[d.symbol])} daily seed bars" if d.symbol in daily_history else ""
        log.info(
            "deployed %s on %s [%s] at %.0f%% size, %d 1m seed bars%s (%s)",
            d.strategy, pair_label, spec.session, d.size * 100, len(minutes[d.symbol]), hist_note, d.mode.upper(),
        )
    for sym, cat in catalyst_by_symbol.items():
        log.info(
            "armed catalyst %s (%s, %s) on %s [rth] at %.0f%% size, stop -%g%%, target +%g%%, exp %s, %d seed bars (PAPER)",
            cat.id, cat.archetype, cat.status, sym, cat.size * 100, cat.stop_pct, cat.target_pct, cat.expires, len(minutes[sym]),
        )

    micro_rules = load_micro_rules()
    enforce_gauges = micro_rules["mode"] == "enforce"
    gauge_history: dict[str, pd.DataFrame] = {}
    stream_gaps: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    spent_signals: set[str] = set()  # shadow/enforce: entry already tried or skipped; wait for the strategy to go flat
    resting_entries: dict[str, str] = {}  # enforce: entry limit orders live for one decision bar

    def _load_gauge_history() -> None:
        for d in deployments:
            try:
                gauge_history[d.symbol] = load_bars(
                    d.symbol, "1m", GAUGE_SEED_DAYS, "alpaca", session=REGISTRY[d.strategy].session
                )
            except Exception as error:  # gauges degrade to "no_history"; the runner keeps going
                log.warning("gauge history unavailable for %s: %r", d.symbol, error)

    _load_gauge_history()
    log.info("microstructure gauges: mode=%s", micro_rules["mode"])

    def _read_gauges(symbol: str, spec, wants_entry: bool, bar_start: pd.Timestamp) -> tuple[Gauges | None, QuoteSnapshot | None]:
        """Compute and journal the gauges for one decision bar. Never raises: a gauge failure must not stop exits."""
        try:
            quote = _latest_nbbo_quote(stock_data_client, symbol)
            live = minutes[symbol]
            older = gauge_history.get(symbol)
            frame = live if older is None else pd.concat([older[older.index < live.index[0]], live])
            decided_at = live.index[-1] + pd.Timedelta("1min")
            lo = bar_start if spec.timeframe != "1d" else decided_at - pd.Timedelta("5min")
            gauges = compute_gauges(
                frame, decided_at, quote.spread_bps if quote else None,
                spread_cap(symbol, micro_rules, symbol in FUND_SYMBOLS, spec.max_spread_bps), micro_rules,
                gaps=stream_gaps.get(symbol, ()), bar_start=lo,
            )
            journal.record_gauges(
                symbol, spec.name, decided_at.isoformat(), micro_rules["mode"], wants_entry, gauges, quote.mid if quote else None
            )
            return gauges, quote
        except Exception as error:
            log.warning("gauges failed for %s: %r", symbol, error)
            return None, None

    def _execute_leg(
        leg_symbol: str,
        leg_target: float,
        spec,
        equity: float,
        last_equity: float,
        bar_age_s: float,
        closed_at: pd.Timestamp,
        ref_price: float,
        gauges: Gauges | None = None,
        arrival: QuoteSnapshot | None = None,
        shadow: bool = False,
    ) -> None:
        held = _open_position(client, leg_symbol)
        position_usd = float(held.market_value) if held else 0.0
        intent = plan_order(leg_symbol, leg_target, position_usd, equity, limits, bar_age_s)
        if intent is None:
            journal.record(leg_symbol, spec.name, leg_target, None, None, None)
            return
        # Never send a regular RTH DAY buy order after the 16:00 ET close (e.g., calendar strategies
        # that signal on the 15:55 closing bar); the strategy re-signals on the next session open.
        if spec.session == "rth" and intent.side == "buy" and closed_at.time() >= rth_close_time(closed_at):
            journal.record(leg_symbol, spec.name, leg_target, None, None, None)
            log.info("%s deferred post-close buy on %s until next session open", spec.name, leg_symbol)
            return
        if shadow and intent.side == "buy":
            first = leg_symbol not in spent_signals  # journal each signal once, not on every bar it stays on
            spent_signals.add(leg_symbol)
            journal.record(
                leg_symbol, spec.name, leg_target, intent if first else None,
                Decision(False, "shadow: signal only") if first else None, None,
            )
            return
        gated = enforce_gauges and intent.side == "buy"
        if gated and leg_symbol in spent_signals:
            journal.record(leg_symbol, spec.name, leg_target, None, None, None)
            return
        now_et = pd.Timestamp.now(tz=MARKET_TZ)
        use_extended = spec.session != "rth" and not is_rth(now_et)
        if use_extended and session_phase(now_et) == "OVERNIGHT" and intent.side == "buy":
            if not _is_overnight_tradable(client, leg_symbol):
                journal.record(
                    leg_symbol,
                    spec.name,
                    leg_target,
                    intent,
                    check(intent, RiskState(0, 0, position_usd, True), limits),
                    None,
                )
                log.warning("%s skipped overnight buy on %s (asset not overnight_tradable)", spec.name, leg_symbol)
                return
        risk_state = RiskState(
            day_pnl_usd=equity - last_equity,
            orders_today=journal.orders_today(),
            position_usd=position_usd,
            kill_switch=KILL_FILE.exists(),
            drawdown_usd=journal.drawdown_usd(equity),
        )
        decision = check(intent, risk_state, limits)
        if gated and decision.allowed:
            spent_signals.add(leg_symbol)
            if gauges is None or gauges.action == "skip":
                decision = Decision(False, f"gauge skip: {','.join(gauges.flags) or 'stress'}" if gauges else "gauges unavailable")
            else:
                intent = replace(intent, notional_usd=round(intent.notional_usd * gauges.size_mult, 2))
        quote: QuoteSnapshot | None = arrival
        if decision.allowed and (spec.max_spread_bps is not None or spec.limit_order):
            quote = _latest_nbbo_quote(stock_data_client, leg_symbol)
            spread_ok, spread_reason = check_spread_gate(intent.side, quote, spec.max_spread_bps)
            if not spread_ok:
                decision = Decision(False, spread_reason)
        pos_qty = float(held.qty) if held else 0.0
        leg_ref = float(held.current_price) if (held and leg_symbol != spec.name and ref_price <= 0) else ref_price
        if (use_extended or spec.limit_order) and leg_ref <= 0:
            latest = load_bars(leg_symbol, "1m", 1, "alpaca", session=spec.session)
            leg_ref = float(latest["Close"].iloc[-1])
        order_id = (
            _submit(
                client,
                intent,
                extended=use_extended,
                limit_order=spec.limit_order,
                quote=quote,
                ref_price=leg_ref,
                position_qty=pos_qty,
                entry_collar_bps=micro_rules["collar_bps"] if gated else None,
            )
            if decision.allowed
            else None
        )
        if gated and order_id:
            resting_entries[leg_symbol] = order_id
        journal.record(leg_symbol, spec.name, leg_target, intent, decision, order_id)
        if order_id:
            routed_by_quote = spec.limit_order or spec.max_spread_bps is not None
            ref_for_slip = quote.mid if quote is not None and routed_by_quote else (leg_ref if leg_ref > 0 else None)
            gauge_limit = gated and not use_extended and not spec.limit_order
            is_limit = use_extended or spec.limit_order or gauge_limit
            lim_px: float | None = None
            if use_extended and leg_ref > 0:
                _, lim_px = build_extended_limit_params(intent.side, intent.notional_usd, leg_ref, pos_qty)
            elif spec.limit_order and (quote is not None or leg_ref > 0):
                _, lim_px = build_rth_limit_params(intent.side, intent.notional_usd, quote, leg_ref, pos_qty)
            elif gauge_limit and quote is not None:
                _, lim_px = entry_limit(intent.notional_usd, quote.mid, micro_rules["collar_bps"])
            journal.record_order_ref(
                order_id,
                leg_symbol,
                spec.name,
                intent.side,
                closed_at.isoformat(),
                ref_for_slip,
                order_type="limit" if is_limit else "market",
                limit_price=lim_px,
                arrival_mid=quote.mid if quote is not None else None,
            )
        log.info(
            "%s %s %s $%.2f -> %s (%s)", spec.name, intent.side, leg_symbol, intent.notional_usd,
            "SENT" if order_id else "BLOCKED", decision.reason,
        )

    def step(deployment: Deployment) -> None:
        spec = REGISTRY[deployment.strategy]
        symbol = deployment.symbol
        bars = completed_bars(minutes[symbol], spec.timeframe)
        if spec.timeframe == "1d" and symbol in daily_history:
            bars = merge_daily_history(daily_history[symbol], bars)
        bars.attrs["symbol"] = symbol  # event-aware strategies filter by the symbol's own calendar
        if bars.empty or bars.index[-1] == last_bar[symbol]:
            return
        now_et = pd.Timestamp.now(tz=MARKET_TZ)
        if is_prior_day_daily_bar(spec.timeframe, bars.index[-1], now_et):
            # Do not fire a daily strategy on yesterday's bar during today's session.
            last_bar[symbol] = bars.index[-1]
            return
        raw_target = float(target_positions(spec, bars).iloc[-1]) * deployment.size
        if not deployment.short_symbol and raw_target > 0:
            overlay_mult, overlay_snap = current_exposure_multiplier()
            if overlay_mult < 1.0:
                log.info(
                    "crash overlay %s (score=%d): scaling %s on %s by %.1fx",
                    overlay_snap.level if overlay_snap else "?",
                    overlay_snap.score if overlay_snap else -1,
                    spec.name,
                    symbol,
                    overlay_mult,
                )
                raw_target *= overlay_mult
        latest_min = minutes[symbol].index[-1] if not minutes[symbol].empty else None
        closed_at = bar_closed_at(spec.timeframe, bars.index[-1], latest_min)
        bar_age_s = (now_et - closed_at).total_seconds()

        # Read calls may fail; last_bar is only advanced once they succeed, so the next stream
        # bar re-evaluates this bucket instead of skipping it.
        account = client.get_account()
        equity = float(account.equity)
        last_equity = float(account.last_equity)
        journal.record_equity(equity)
        ref_price = float(bars["Close"].iloc[-1])

        # Mark before submitting: a failed submit may still have reached the broker, and
        # retrying it on the next bar could double the order.
        last_bar[symbol] = bars.index[-1]

        if raw_target == 0:
            spent_signals.difference_update(deployment.symbols)
        for sym in deployment.symbols:
            stale = resting_entries.pop(sym, None)
            if stale is not None:
                try:
                    client.cancel_order_by_id(stale)
                except APIError:  # already filled or gone
                    pass
        gauges, arrival = _read_gauges(symbol, spec, raw_target > 0, bars.index[-1])

        if deployment.short_symbol:
            # Signed pair: + holds symbol, - holds short_symbol, 0 is flat. Close opposite leg first.
            long_target = max(raw_target, 0.0)
            short_target = max(-raw_target, 0.0)
            legs = [
                (symbol, long_target, ref_price),
                (deployment.short_symbol, short_target, 0.0),
            ]
            # Order flat/exit leg before active buy leg so we never hold both simultaneously.
            legs.sort(key=lambda item: item[1])
            for leg_sym, leg_tgt, leg_ref in legs:
                own = leg_sym == symbol  # gauges are read on the long leg only
                _execute_leg(
                    leg_sym, leg_tgt, spec, equity, last_equity, bar_age_s, closed_at, leg_ref,
                    gauges if own else None, arrival if own else None, deployment.is_shadow,
                )
        else:
            _execute_leg(
                symbol, max(raw_target, 0.0), spec, equity, last_equity, bar_age_s, closed_at, ref_price, gauges, arrival,
                deployment.is_shadow,
            )

    def check_missed_exits() -> None:
        """Exit held daily sleeves whose rule says flat but whose symbol never printed near the close.

        Exits only: an entry would rest on a stale price, and no backtest assumes that.
        """
        now_et = pd.Timestamp.now(tz=MARKET_TZ)
        if not is_rth(now_et):
            return
        for deployment in deployments:
            spec, symbol = REGISTRY[deployment.strategy], deployment.symbol
            done = last_bar[symbol]
            if spec.timeframe != "1d" or deployment.short_symbol or (done is not None and done.date() == now_et.date()):
                continue
            try:
                held = _open_position(client, symbol)
                if held is None:
                    continue
                bars = merge_daily_history(
                    daily_history[symbol], completed_bars(with_closing_minute(minutes[symbol], now_et), "1d")
                )
                bars.attrs["symbol"] = symbol
                if float(target_positions(spec, bars).iloc[-1]) > 0:
                    continue
                account = client.get_account()
                last_bar[symbol] = bars.index[-1]  # before submitting, so a late print cannot send a second exit
                spent_signals.discard(symbol)
                log.warning("no print near the close on %s; exiting %s on the timed check", symbol, spec.name)
                _execute_leg(
                    symbol, 0.0, spec, float(account.equity), float(account.last_equity), 0.0, now_et,
                    float(bars["Close"].iloc[-1]),
                )
            except Exception:  # one symbol's failure must not skip the others
                log.exception("timed exit check failed for %s", symbol)

    def _persist_catalyst_status(cat_id: str, next_status: str, note: str) -> Catalyst | None:
        all_cats = load_catalysts(CATALYSTS_FILE)
        updated = set_catalyst_status(all_cats, cat_id, next_status, note)
        save_catalysts(CATALYSTS_FILE, updated)
        return next((c for c in updated if c.id == cat_id), None)

    def step_catalyst(symbol: str) -> None:
        cat = catalyst_by_symbol.get(symbol)
        if cat is None or cat.status not in ("approved", "active"):
            return
        bars_15m = completed_bars(minutes[symbol], "15m")
        now_et = pd.Timestamp.now(tz=MARKET_TZ)
        if cat.status == "approved":
            if bars_15m.empty or bars_15m.index[-1] == last_bar[symbol]:
                return
            closed_at = bars_15m.index[-1] + timeframe_delta("15m")
            eval_stamp = bars_15m.index[-1]
        else:
            # Active catalysts check stop/target/expiry on every 1m bar for fast protection.
            closed_at = minutes[symbol].index[-1] + timeframe_delta("1m")
            eval_stamp = minutes[symbol].index[-1]
        bar_age_s = (now_et - closed_at).total_seconds()

        account = client.get_account()
        equity = float(account.equity)
        last_equity = float(account.last_equity)
        held = _open_position(client, symbol)
        position_usd = float(held.market_value) if held else 0.0
        pos_qty = float(held.qty) if held else 0.0
        avg_entry = float(held.avg_entry_price) if held else 0.0
        last_px = float(minutes[symbol]["Close"].iloc[-1])
        journal.record_equity(equity)

        action = evaluate_catalyst(
            cat,
            bars_15m,
            now_et=now_et,
            position_qty=pos_qty,
            avg_entry_price=avg_entry,
            last_price=last_px,
        )
        strat_label = f"catalyst:{cat.id}"
        intent = plan_order(symbol, action.target, position_usd, equity, limits, bar_age_s)
        last_bar[symbol] = eval_stamp

        if intent is None:
            journal.record(symbol, strat_label, action.target, None, None, None)
            if action.next_status:
                updated = _persist_catalyst_status(cat.id, action.next_status, action.reason)
                if updated is not None:
                    catalyst_by_symbol[symbol] = updated
                log.info("%s %s -> %s (%s)", strat_label, symbol, action.next_status, action.reason)
            return

        if intent.side == "buy" and closed_at.time() >= SESSION_END:
            journal.record(symbol, strat_label, action.target, None, None, None)
            log.info("%s deferred post-close buy on %s until next session open", strat_label, symbol)
            return

        risk_state = RiskState(
            day_pnl_usd=equity - last_equity,
            orders_today=journal.orders_today(),
            position_usd=position_usd,
            kill_switch=KILL_FILE.exists(),
            drawdown_usd=journal.drawdown_usd(equity),
        )
        decision = check(intent, risk_state, limits)
        order_id = _submit(client, intent) if decision.allowed else None
        journal.record(symbol, strat_label, action.target, intent, decision, order_id)
        if order_id:
            journal.record_order_ref(
                order_id,
                symbol,
                strat_label,
                intent.side,
                closed_at.isoformat(),
                last_px if last_px > 0 else None,
                order_type="market",
            )
        log.info(
            "%s %s %s $%.2f -> %s (%s; %s)",
            strat_label, intent.side, symbol, intent.notional_usd,
            "SENT" if order_id else "BLOCKED", decision.reason, action.reason,
        )
        if order_id and action.next_status:
            updated = _persist_catalyst_status(cat.id, action.next_status, action.reason)
            if updated is not None:
                catalyst_by_symbol[symbol] = updated

    def handle(symbol: str, row: pd.DataFrame) -> None:
        """Runs on the single worker thread, so all runner state is touched by one thread only."""
        if row.index[0] <= minutes[symbol].index[-1]:
            return
        prev_ts = minutes[symbol].index[-1]
        dep_session = REGISTRY[by_symbol[symbol].strategy].session if symbol in by_symbol else "rth"
        minutes[symbol], gap = ingest(
            symbol,
            minutes[symbol],
            row,
            lambda: load_bars(symbol, "1m", BACKFILL_DAYS, "alpaca", session=dep_session),
        )
        if gap is not None:
            if gap.likely_iex_empty:
                log.info("quiet IEX minute on %s (1 min absent in REST history); not counted as a feed gap", symbol)
            else:
                if gap.unfilled > 0:
                    stream_gaps.setdefault(symbol, []).append(
                        (prev_ts + pd.Timedelta("1min"), row.index[0] - pd.Timedelta("1min"))
                    )
                journal.record_gap(gap)
                log.warning("feed gap on %s: %d minutes missing, %d backfilled", symbol, gap.missing, gap.filled)
        try:
            if symbol in by_symbol:
                step(by_symbol[symbol])
            elif symbol in catalyst_by_symbol:
                step_catalyst(symbol)
        except (APIError, RequestException) as error:
            log.error("broker call failed for %s, will retry on the next bar: %r", symbol, error)

    # Blocking REST calls run off the event loop so the websocket keeps reading and answering pings.
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trader-step")

    async def on_bar(bar) -> None:
        symbol = bar.symbol
        ts = pd.Timestamp(bar.timestamp).tz_convert(MARKET_TZ)
        if symbol not in by_symbol and symbol not in catalyst_by_symbol:
            return
        dep_session = REGISTRY[by_symbol[symbol].strategy].session if symbol in by_symbol else "rth"
        if not in_session(ts, dep_session):
            return
        row = pd.DataFrame([[bar.open, bar.high, bar.low, bar.close, bar.volume]], columns=list(COLUMNS), index=[ts])
        try:
            await asyncio.get_running_loop().run_in_executor(worker, handle, symbol, row)
        except Exception:  # never let one bar's failure tear down the stream
            log.exception("unexpected error handling %s bar at %s; stream continues", symbol, ts)

    try:
        while True:
            wait_s = seconds_until_active(pd.Timestamp.now(tz=MARKET_TZ), deployed_sessions, STREAM_OPEN_BUFFER_MIN)
            if wait_s > 0:
                log.info("market closed (%s); sleeping %.0f minutes until next session", stream_session, wait_s / 60.0)
                time.sleep(wait_s)
                # Refresh recent bars right before the new session opens.
                minutes.update({
                    d.symbol: load_bars(d.symbol, "1m", SEED_DAYS, "alpaca", session=REGISTRY[d.strategy].session)
                    for d in deployments
                })
                daily_history.update({
                    d.symbol: load_bars(d.symbol, "1d", DAILY_SEED_DAYS, "alpaca")
                    for d in deployments
                    if REGISTRY[d.strategy].timeframe == "1d"
                })
                for sym in catalyst_by_symbol:
                    minutes[sym] = load_bars(sym, "1m", SEED_DAYS, "alpaca", session="rth")
                last_bar.update({sym: None for sym in all_stream_symbols})
                stream_gaps.clear()
                _load_gauge_history()

            stream = StockDataStream(key, secret, feed=stream_feed, data_timeout=STREAM_DATA_TIMEOUT_S)
            stream.subscribe_bars(on_bar, *all_stream_symbols)
            close_in_s = seconds_until_pause(pd.Timestamp.now(tz=MARKET_TZ), deployed_sessions, STREAM_CLOSE_BUFFER_MIN)
            stop_timer = threading.Timer(close_in_s, stream.stop)
            # Order logic stays on the single worker thread; the timers only queue the check.
            now_et = pd.Timestamp.now(tz=MARKET_TZ)
            close = rth_close_time(now_et)
            close_at = now_et.normalize() + pd.Timedelta(hours=close.hour, minutes=close.minute)
            timers = [stop_timer] + [
                threading.Timer(max(0.0, (close_at - now_et).total_seconds() - m * 60.0), worker.submit, [check_missed_exits])
                for m in CLOSE_CHECK_MINUTES
                if now_et < close_at
            ]
            for timer in timers:
                timer.daemon = True
                timer.start()
            try:
                stream.run()
            finally:
                for timer in timers:
                    timer.cancel()
    finally:
        worker.shutdown(wait=True)


def _fills_today(client, symbol: str) -> tuple[Fill, ...]:
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest

    midnight = pd.Timestamp.now(tz=MARKET_TZ).normalize().to_pydatetime()
    orders = client.get_orders(GetOrdersRequest(status=QueryOrderStatus.CLOSED, symbols=[symbol], after=midnight))
    return tuple(
        Fill(order.side.value, float(order.filled_qty), float(order.filled_avg_price))
        for order in orders
        if order.filled_avg_price is not None and float(order.filled_qty) > 0
    )


def _prior_close(symbol: str) -> float:
    """Last trading day's close before today (used when a carried-over position is closed flat)."""
    try:
        bars = load_bars(symbol, "1d", 7, "alpaca")
        today = pd.Timestamp.now(tz=MARKET_TZ).normalize()
        prior = bars[bars.index.normalize() < today]
        return float(prior["Close"].iloc[-1]) if not prior.empty else 0.0
    except Exception as error:
        log.warning("could not fetch prior close for %s: %r", symbol, error)
        return 0.0


def reconcile_paper_slippage(journal: Journal | None = None, fetch_bar_open: bool = True) -> int:
    """Pull filled prices from Alpaca paper account for any unreconciled orders in journal.db."""
    client = _paper_client()
    j = journal or Journal()
    bar_cache: dict[tuple[str, str], pd.DataFrame | None] = {}

    def _bar_loader(symbol: str, ref_ts: pd.Timestamp) -> pd.DataFrame | None:
        if not fetch_bar_open:
            return None
        key = (symbol, ref_ts.strftime("%Y-%m-%d"))
        if key not in bar_cache:
            try:
                days = max(2, int((pd.Timestamp.now(tz="UTC") - ref_ts.tz_convert("UTC")).days) + 2)
                bar_cache[key] = load_bars(symbol, "1m", min(days, 30), "alpaca")
            except Exception:
                bar_cache[key] = None
        return bar_cache[key]

    return reconcile_fills(j, client, bar_loader=_bar_loader if fetch_bar_open else None)


def build_report(kind: str, deployments: tuple[Deployment, ...]) -> str:
    """Gather live numbers from the paper account and journal, render and save the report."""
    client = _paper_client()
    limits, _ = _resolve_startup_limits()
    journal = Journal()
    try:
        reconcile_fills(journal, client)
    except Exception as error:
        log.warning("slippage reconciliation skipped during report: %r", error)
    account = client.get_account()
    equity = float(account.equity)

    now_ts = pd.Timestamp.now(tz=MARKET_TZ)
    rows = []
    for d in deployments:
        held = _open_position(client, d.symbol)
        fills = _fills_today(client, d.symbol)
        evaluations, blocked = journal.counts_today(d.symbol)
        gaps, unfilled = journal.gaps_today(d.symbol)
        position_qty = float(held.qty) if held else 0.0
        position_usd = float(held.market_value) if held else 0.0
        entry_price = float(getattr(held, "avg_entry_price", 0.0) or 0.0) if held else 0.0
        current_price = float(held.current_price) if held else 0.0
        open_pnl_usd = float(getattr(held, "unrealized_pl", 0.0) or 0.0) if held else 0.0
        open_pnl_pct = float(getattr(held, "unrealized_plpc", 0.0) or 0.0) * 100.0 if held else 0.0
        bought_qty = sum(f.qty for f in fills if f.side == "buy")
        sold_qty = sum(f.qty for f in fills if f.side == "sell")
        carried_qty = position_qty - (bought_qty - sold_qty)
        if held is not None:
            prior_close = float(held.lastday_price)
        elif abs(carried_qty) > 1e-9:
            prior_close = _prior_close(d.symbol)
        else:
            prior_close = 0.0

        sym_bars: pd.DataFrame | None = None
        spec = REGISTRY.get(d.strategy)
        if spec is not None:
            try:
                lookback = DAILY_SEED_DAYS if spec.timeframe == "1d" else SEED_DAYS
                sym_bars = load_bars(d.symbol, spec.timeframe, lookback, "alpaca", session=spec.session)
            except Exception as error:
                log.warning("could not fetch bars for trigger snapshot %s/%s: %r", d.strategy, d.symbol, error)
        snap = describe_trigger(
            d.strategy,
            d.symbol,
            sym_bars,
            now=now_ts,
            is_open=abs(position_usd) >= 1.0,
            entry_price=entry_price or None,
        )
        if current_price <= 0.0 and snap.current_price is not None:
            current_price = snap.current_price

        rows.append(
            DeploymentStatus(
                strategy=d.strategy,
                symbol=d.symbol,
                size=d.size,
                position_usd=position_usd,
                day_pnl_usd=day_pnl(
                    fills,
                    position_qty=position_qty,
                    last_price=float(held.current_price) if held else 0.0,
                    prior_close=prior_close,
                ),
                buys=sum(f.side == "buy" for f in fills),
                sells=sum(f.side == "sell" for f in fills),
                blocked=blocked,
                evaluations=evaluations,
                gaps=gaps,
                unfilled_minutes=unfilled,
                qty=position_qty,
                entry_price=entry_price,
                current_price=current_price,
                open_pnl_usd=open_pnl_usd,
                open_pnl_pct=open_pnl_pct,
                trigger_state=snap.state,
                trigger_detail=f"SHADOW, no new entries: {snap.detail}" if d.is_shadow else snap.detail,
                fills=fills,
            )
        )

    status = AccountStatus(
        equity_usd=equity,
        day_pnl_usd=equity - float(account.last_equity),
        drawdown_usd=journal.drawdown_usd(equity),
        kill_switch=KILL_FILE.exists(),
    )
    slip_vals = [
        r.slip_vs_open_bps if r.slip_vs_open_bps is not None else r.slip_vs_signal_bps
        for r in journal.slippage_records()
        if r.fill_price is not None
    ]
    slip_summary = summarize_slippage([v for v in slip_vals if v is not None])
    slippage_line = ""
    if slip_summary is not None:
        tag = "EXCEEDS ASSUMED" if slip_summary.exceeds_assumed else "OK"
        slippage_line = (
            f"Slippage (n={slip_summary.count}): mean {slip_summary.mean_bps:+.1f} bp, "
            f"median {slip_summary.median_bps:+.1f} bp vs {slip_summary.assumed_bps:g} bp assumed [{tag}]"
        )
    regime_snap = load_crash_snapshot()
    regime_line = ""
    if regime_snap is not None:
        regime_line = (
            f"Macro regime ({regime_snap.as_of}): {regime_snap.level} "
            f"(score {regime_snap.score}/16, long-equity cap {regime_snap.exposure_multiplier:.1f}x)"
        )
    now = dt.datetime.now(dt.timezone.utc).astimezone(pd.Timestamp.now(tz=MARKET_TZ).tzinfo)
    text = render_report(
        kind, f"{now:%Y-%m-%d %H:%M} ET", status, limits, tuple(rows),
        slippage_line=slippage_line, regime_line=regime_line,
    )
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / f"{now:%Y-%m-%d}-{kind}.md").write_text(text + "\n")
    return text
