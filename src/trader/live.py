"""Paper-trading runner: one Alpaca minute-bar stream feeding every deployed strategy.

PAPER ONLY. The trading client is constructed with paper=True and there is no flag to
change that; going live is a deliberate code change made by the account owner.

Stop new entries at any time by creating a file named KILL in the working directory.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
from pathlib import Path

import pandas as pd

from trader.bars import COLUMNS, MARKET_TZ, completed_bars, timeframe_delta
from trader.data import SESSION_END, SESSION_START, load_bars
from trader.deploy import Deployment
from trader.journal import Journal
from trader.risk import OrderIntent, RiskLimits, RiskState, check, plan_order
from trader.status import AccountStatus, DeploymentStatus, Fill, day_pnl, render_report
from trader.strategy import REGISTRY, target_positions

log = logging.getLogger("trader.live")

KILL_FILE = Path("KILL")
REPORTS_DIR = Path("reports")
SEED_DAYS = 5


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
    return TradingClient(key, secret, paper=True)


def _open_position(client, symbol: str):
    from alpaca.common.exceptions import APIError

    try:
        return client.get_open_position(symbol)
    except APIError:  # Alpaca answers 404 when there is no open position
        return None


def _submit(client, intent: OrderIntent) -> str:
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest

    if intent.side == "sell":
        return str(client.close_position(intent.symbol).id)
    request = MarketOrderRequest(
        symbol=intent.symbol, notional=intent.notional_usd, side=OrderSide.BUY, time_in_force=TimeInForce.DAY
    )
    return str(client.submit_order(order_data=request).id)


def run_paper(deployments: tuple[Deployment, ...]) -> None:
    from alpaca.common.exceptions import APIError
    from alpaca.data.enums import DataFeed
    from alpaca.data.live import StockDataStream

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not deployments:
        raise ValueError("nothing deployed; add one with: trader deploy add <strategy> <symbol> --size <fraction>")
    key, secret = _require_keys()
    limits = limits_from_env()
    client = _paper_client()
    journal = Journal()

    by_symbol = {d.symbol: d for d in deployments}
    minutes = {d.symbol: load_bars(d.symbol, "1m", SEED_DAYS, "alpaca") for d in deployments}
    last_bar: dict[str, pd.Timestamp | None] = {d.symbol: None for d in deployments}
    for d in deployments:
        log.info("deployed %s on %s at %.0f%% size, %d seed bars (PAPER)", d.strategy, d.symbol, d.size * 100, len(minutes[d.symbol]))

    def step(deployment: Deployment) -> None:
        spec = REGISTRY[deployment.strategy]
        symbol = deployment.symbol
        bars = completed_bars(minutes[symbol], spec.timeframe)
        if bars.empty or bars.index[-1] == last_bar[symbol]:
            return
        last_bar[symbol] = bars.index[-1]
        target = float(target_positions(spec, bars).iloc[-1]) * deployment.size
        closed_at = bars.index[-1] + timeframe_delta(spec.timeframe)
        bar_age_s = (pd.Timestamp.now(tz=MARKET_TZ) - closed_at).total_seconds()

        account = client.get_account()
        equity = float(account.equity)
        held = _open_position(client, symbol)
        position_usd = float(held.market_value) if held else 0.0
        journal.record_equity(equity)
        intent = plan_order(symbol, target, position_usd, equity, limits, bar_age_s)
        if intent is None:
            journal.record(symbol, spec.name, target, None, None, None)
            return
        risk_state = RiskState(
            day_pnl_usd=equity - float(account.last_equity),
            orders_today=journal.orders_today(),
            position_usd=position_usd,
            kill_switch=KILL_FILE.exists(),
            drawdown_usd=journal.drawdown_usd(equity),
        )
        decision = check(intent, risk_state, limits)
        order_id = _submit(client, intent) if decision.allowed else None
        journal.record(symbol, spec.name, target, intent, decision, order_id)
        log.info(
            "%s %s %s $%.2f -> %s (%s)", spec.name, intent.side, symbol, intent.notional_usd,
            "SENT" if order_id else "BLOCKED", decision.reason,
        )

    async def on_bar(bar) -> None:
        symbol = bar.symbol
        ts = pd.Timestamp(bar.timestamp).tz_convert(MARKET_TZ)
        if symbol not in by_symbol or not SESSION_START <= ts.time() < SESSION_END or ts <= minutes[symbol].index[-1]:
            return
        row = pd.DataFrame([[bar.open, bar.high, bar.low, bar.close, bar.volume]], columns=list(COLUMNS), index=[ts])
        minutes[symbol] = pd.concat([minutes[symbol], row])
        try:
            step(by_symbol[symbol])
        except APIError as error:
            log.error("broker call failed for %s, skipping this bar: %s", symbol, error)

    stream = StockDataStream(key, secret, feed=DataFeed.IEX)
    stream.subscribe_bars(on_bar, *by_symbol)
    stream.run()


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


def build_report(kind: str, deployments: tuple[Deployment, ...]) -> str:
    """Gather live numbers from the paper account and journal, render and save the report."""
    client = _paper_client()
    limits = limits_from_env()
    journal = Journal()
    account = client.get_account()
    equity = float(account.equity)

    rows = []
    for d in deployments:
        held = _open_position(client, d.symbol)
        fills = _fills_today(client, d.symbol)
        evaluations, blocked = journal.counts_today(d.symbol)
        rows.append(
            DeploymentStatus(
                strategy=d.strategy,
                symbol=d.symbol,
                size=d.size,
                position_usd=float(held.market_value) if held else 0.0,
                day_pnl_usd=day_pnl(
                    fills,
                    position_qty=float(held.qty) if held else 0.0,
                    last_price=float(held.current_price) if held else 0.0,
                    prior_close=float(held.lastday_price) if held else 0.0,
                ),
                buys=sum(f.side == "buy" for f in fills),
                sells=sum(f.side == "sell" for f in fills),
                blocked=blocked,
                evaluations=evaluations,
            )
        )

    status = AccountStatus(
        equity_usd=equity,
        day_pnl_usd=equity - float(account.last_equity),
        drawdown_usd=journal.drawdown_usd(equity),
        kill_switch=KILL_FILE.exists(),
    )
    now = dt.datetime.now(dt.timezone.utc).astimezone(pd.Timestamp.now(tz=MARKET_TZ).tzinfo)
    text = render_report(kind, f"{now:%Y-%m-%d %H:%M} ET", status, limits, tuple(rows))
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / f"{now:%Y-%m-%d}-{kind}.md").write_text(text + "\n")
    return text
