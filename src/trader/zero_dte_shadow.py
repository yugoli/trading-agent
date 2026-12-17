"""SPXW / SPY 0DTE credit spread shadow runner (read-only market data, zero orders).

Mirrors the 4-strategy 0DTE credit-spread architecture:
  - trend_put:     bullish trend -> sell put credit spread (stop 150% of credit)
  - trend_call:    bearish trend -> sell call credit spread (stop 150% of credit)
  - range_condor:  ranging tape  -> sell iron condor (stop 100% of credit)
  - reversal_fade: extreme move  -> sell reversal credit spread (no stop, hold to expiry)

Short strikes are picked at 15-25 delta (target 20d) from each strike's own implied volatility.
Long wings sit 50-100 pts away on SPX (5-10 pts on SPY) to cap margin.
Fills assume sell-at-bid / buy-at-ask plus $1.20/leg commission, and also log a slippage-shocked
stop fill (+$0.50/spread) so fast-tape stop slippage is visible in the ledger.

Data feeds:
  - yfinance (default, free, zero keys): real SPXW 0DTE chains + 1-min ^SPX bars (~15m delayed)
  - pluggable interface for Schwab Market Data API once approved.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from trader.options_condor import CONTRACT_MULT, DEFAULT_RATE, call_delta, put_delta

ET = ZoneInfo("America/New_York")
DEFAULT_LEDGER_PATH = Path("registry/spx_0dte_shadow.jsonl")
DEFAULT_STATE_PATH = Path("registry/spx_0dte_state.json")
COMMISSION_PER_LEG = 1.20
DEFAULT_SLIPPAGE_SHOCK = 0.50  # extra $/share adverse fill on 0DTE stop-market

StrategyName = Literal["trend_put", "trend_call", "range_condor", "reversal_fade"]
SideKind = Literal["put_spread", "call_spread", "iron_condor"]


class ZeroDteError(ValueError):
    pass


@dataclass(frozen=True)
class OptionQuote:
    symbol: str
    option_type: Literal["put", "call"]
    strike: float
    bid: float
    ask: float
    iv: float
    delta: float


@dataclass(frozen=True)
class ChainSnapshot:
    ts: str
    underlying: str
    expiry: str
    spot: float
    minutes_to_expiry: float
    puts: list[OptionQuote]
    calls: list[OptionQuote]
    feed: str = "yfinance"
    quote_ts: str = ""
    lag_min: float = 0.0


@dataclass(frozen=True)
class SpreadLegs:
    kind: SideKind
    short_put: OptionQuote | None = None
    long_put: OptionQuote | None = None
    short_call: OptionQuote | None = None
    long_call: OptionQuote | None = None

    @property
    def width(self) -> float:
        widths: list[float] = []
        if self.short_put and self.long_put:
            widths.append(abs(self.short_put.strike - self.long_put.strike))
        if self.short_call and self.long_call:
            widths.append(abs(self.long_call.strike - self.short_call.strike))
        return max(widths) if widths else 0.0

    @property
    def num_legs(self) -> int:
        return sum(x is not None for x in (self.short_put, self.long_put, self.short_call, self.long_call))

    @property
    def entry_credit(self) -> float:
        """Natural entry credit: sell short at bid, buy long at ask."""
        c = 0.0
        if self.short_put and self.long_put:
            c += self.short_put.bid - self.long_put.ask
        if self.short_call and self.long_call:
            c += self.short_call.bid - self.long_call.ask
        return round(c, 4)

    def describe(self) -> str:
        parts: list[str] = []
        if self.short_put and self.long_put:
            parts.append(f"{self.long_put.strike:g}/{self.short_put.strike:g}P")
        if self.short_call and self.long_call:
            parts.append(f"{self.short_call.strike:g}/{self.long_call.strike:g}C")
        return "+".join(parts)


@dataclass
class ShadowPosition:
    pos_id: str
    strategy: StrategyName
    kind: SideKind
    underlying: str
    expiry: str
    opened_at: str
    entry_spot: float
    width: float
    num_legs: int
    entry_credit: float  # $/share before commission
    entry_commission_usd: float
    stop_mult: float | None  # e.g. 1.0, 1.5, 4.0, or None (no stop)
    max_loss_usd: float
    legs: dict[str, dict[str, Any]]  # role -> {symbol, strike, bid, ask, iv, delta}
    status: Literal["open", "stopped", "expired"] = "open"
    closed_at: str | None = None
    close_debit: float | None = None
    close_commission_usd: float = 0.0
    pnl_usd: float | None = None
    shocked_pnl_usd: float | None = None
    last_mark_debit: float | None = None
    max_adverse_debit: float = 0.0
    last_spread_width: float | None = None
    reason: str = ""


@dataclass(frozen=True)
class RegimeSignal:
    spot: float
    open_price: float
    or_high: float
    or_low: float
    ema20: float
    ema20_slope: float
    move_from_open_pct: float
    day_range_pct: float
    zscore: float
    triggered: list[tuple[StrategyName, str]] = field(default_factory=list)


# --- Time & Delta Math ----------------------------------------------------------------------


def minutes_to_close(now_et: dt.datetime) -> float:
    close_et = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
    return max(1.0, (close_et - now_et).total_seconds() / 60.0)


def compute_option_delta(
    spot: float,
    strike: float,
    minutes_left: float,
    iv: float,
    option_type: Literal["put", "call"],
    rate: float = DEFAULT_RATE,
) -> float:
    """BS delta using each strike's own implied volatility and remaining 0DTE time."""
    if iv <= 0 or minutes_left <= 0:
        if option_type == "put":
            return -1.0 if spot < strike else 0.0
        return 1.0 if spot > strike else 0.0
    t_years = minutes_left / (252.0 * 390.0)
    if option_type == "put":
        return put_delta(spot, strike, t_years, iv, rate)
    return call_delta(spot, strike, t_years, iv, rate)


# --- Strike Selection -----------------------------------------------------------------------


def pick_short_strike(
    quotes: list[OptionQuote],
    *,
    min_abs_delta: float = 0.15,
    max_abs_delta: float = 0.25,
    target_abs_delta: float = 0.20,
) -> OptionQuote | None:
    """Pick liquid short strike inside [15, 25] delta band closest to target delta."""
    valid = [q for q in quotes if q.bid > 0 and q.ask >= q.bid and q.iv > 0]
    in_band = [q for q in valid if min_abs_delta <= abs(q.delta) <= max_abs_delta]
    pool = in_band if in_band else [q for q in valid if 0.08 <= abs(q.delta) <= 0.35]
    if not pool:
        return None
    return min(pool, key=lambda q: abs(abs(q.delta) - target_abs_delta))


def pick_long_wing(
    quotes: list[OptionQuote],
    short_strike: float,
    option_type: Literal["put", "call"],
    width: float,
) -> OptionQuote | None:
    target = short_strike - width if option_type == "put" else short_strike + width
    valid = [
        q
        for q in quotes
        if q.ask > 0
        and ((option_type == "put" and q.strike < short_strike) or (option_type == "call" and q.strike > short_strike))
    ]
    if not valid:
        return None
    return min(valid, key=lambda q: abs(q.strike - target))


def build_spread(
    snap: ChainSnapshot,
    kind: SideKind,
    *,
    width: float = 50.0,
    target_delta: float = 0.20,
) -> SpreadLegs | None:
    sp = lp = sc = lc = None
    if kind in ("put_spread", "iron_condor"):
        sp = pick_short_strike(snap.puts, target_abs_delta=target_delta)
        if sp is None:
            return None
        lp = pick_long_wing(snap.puts, sp.strike, "put", width)
        if lp is None:
            return None
    if kind in ("call_spread", "iron_condor"):
        sc = pick_short_strike(snap.calls, target_abs_delta=target_delta)
        if sc is None:
            return None
        lc = pick_long_wing(snap.calls, sc.strike, "call", width)
        if lc is None:
            return None
    legs = SpreadLegs(kind=kind, short_put=sp, long_put=lp, short_call=sc, long_call=lc)
    if legs.entry_credit <= 0:
        return None
    return legs


# --- 4-Strategy Regime Signals --------------------------------------------------------------


def evaluate_regime(bars: pd.DataFrame) -> RegimeSignal:
    """Classify intraday tape from 1-min bars (09:30 ET onward) into the 4 strategies."""
    if bars.empty or len(bars) < 5:
        raise ZeroDteError("need at least 5 intraday 1-min bars to evaluate regime")

    closes = bars["Close"].astype(float)
    highs = bars["High"].astype(float)
    lows = bars["Low"].astype(float)

    spot = float(closes.iloc[-1])
    open_price = float(bars["Open"].astype(float).iloc[0])

    # First 30 minutes = opening range (09:30-10:00 ET)
    or_slice = bars.iloc[: min(30, len(bars))]
    or_high = float(or_slice["High"].astype(float).max())
    or_low = float(or_slice["Low"].astype(float).min())

    ema20_series = closes.ewm(span=min(20, len(closes)), adjust=False).mean()
    ema20 = float(ema20_series.iloc[-1])
    ema20_prev = float(ema20_series.iloc[max(0, len(ema20_series) - 6)])
    ema20_slope = ema20 - ema20_prev

    move_from_open_pct = (spot - open_price) / open_price * 100.0
    day_range_pct = (float(highs.max()) - float(lows.min())) / open_price * 100.0
    std = float(closes.std(ddof=0))
    mean = float(closes.mean())
    zscore = (spot - mean) / std if std > 1e-9 else 0.0

    triggered: list[tuple[StrategyName, str]] = []

    # 1. Bullish trend -> sell put credit spread
    if spot > or_high and spot > ema20 and ema20_slope > 0:
        triggered.append(("trend_put", f"spot {spot:.2f} > ORH {or_high:.2f}, EMA20 rising"))

    # 2. Bearish trend -> sell call credit spread
    if spot < or_low and spot < ema20 and ema20_slope < 0:
        triggered.append(("trend_call", f"spot {spot:.2f} < ORL {or_low:.2f}, EMA20 falling"))

    # 3. Ranging tape -> sell iron condor
    if or_low <= spot <= or_high and day_range_pct <= 0.80 and abs(zscore) <= 1.2:
        triggered.append(("range_condor", f"inside OR [{or_low:.2f}, {or_high:.2f}], range {day_range_pct:.2f}%"))

    # 4. Reversal fade (no stop) -> extreme move + 3-bar stall
    last3 = closes.iloc[-3:].to_list()
    if abs(move_from_open_pct) >= 0.65 or abs(zscore) >= 2.0:
        if move_from_open_pct > 0 and last3[-1] <= max(last3[:-1]):
            triggered.append(("reversal_fade", f"up extreme {move_from_open_pct:+.2f}% (z={zscore:+.2f}) stalling -> call spread"))
        elif move_from_open_pct < 0 and last3[-1] >= min(last3[:-1]):
            triggered.append(("reversal_fade", f"down extreme {move_from_open_pct:+.2f}% (z={zscore:+.2f}) stalling -> put spread"))

    return RegimeSignal(
        spot=round(spot, 2),
        open_price=round(open_price, 2),
        or_high=round(or_high, 2),
        or_low=round(or_low, 2),
        ema20=round(ema20, 2),
        ema20_slope=round(ema20_slope, 3),
        move_from_open_pct=round(move_from_open_pct, 3),
        day_range_pct=round(day_range_pct, 3),
        zscore=round(zscore, 2),
        triggered=triggered,
    )


def strategy_defaults(strategy: StrategyName, move_from_open_pct: float) -> tuple[SideKind, float | None]:
    """Return (spread_kind, stop_multiple_of_credit)."""
    if strategy == "trend_put":
        return "put_spread", 1.5
    if strategy == "trend_call":
        return "call_spread", 1.5
    if strategy == "range_condor":
        return "iron_condor", 1.0
    # reversal_fade: sell call spread against up extreme, put spread against down extreme; no stop
    kind: SideKind = "call_spread" if move_from_open_pct >= 0 else "put_spread"
    return kind, None


# --- Live Feed (yfinance SPXW / SPY 0DTE) ---------------------------------------------------


def fetch_yfinance_snapshot(
    symbol: str = "^SPX",
    *,
    now_et: dt.datetime | None = None,
) -> tuple[ChainSnapshot, pd.DataFrame]:
    """Fetch live/near-live 0DTE option chain + 1-min intraday bars via yfinance (free, no keys)."""
    import yfinance as yf

    now = now_et or dt.datetime.now(ET)
    ticker = yf.Ticker(symbol)
    bars = ticker.history(period="1d", interval="1m")
    if bars.empty:
        raise ZeroDteError(f"no 1-min intraday bars returned for {symbol}")

    exps = list(ticker.options or ())
    if not exps:
        raise ZeroDteError(f"no option expirations returned for {symbol}")

    today_iso = now.date().isoformat()
    expiry = today_iso if today_iso in exps else exps[0]
    spot = float(bars["Close"].astype(float).iloc[-1])

    # Align T and quote_ts to the actual bar timestamp (yfinance ^SPX + OPRA chains are ~15m delayed)
    bar_ts = bars.index[-1]
    if hasattr(bar_ts, "to_pydatetime"):
        bar_dt = bar_ts.to_pydatetime()
    else:
        bar_dt = now
    if bar_dt.tzinfo is None:
        bar_dt = bar_dt.replace(tzinfo=ET)
    else:
        bar_dt = bar_dt.astimezone(ET)
    lag_min = max(0.0, (now - bar_dt).total_seconds() / 60.0)
    mins_left = minutes_to_close(bar_dt)

    chain = ticker.option_chain(expiry)
    puts: list[OptionQuote] = []
    calls: list[OptionQuote] = []

    for opt_type, df, out in (("put", chain.puts, puts), ("call", chain.calls, calls)):
        for row in df.itertuples(index=False):
            strike = float(getattr(row, "strike", 0.0) or 0.0)
            bid = float(getattr(row, "bid", 0.0) or 0.0)
            ask = float(getattr(row, "ask", 0.0) or 0.0)
            iv = float(getattr(row, "impliedVolatility", 0.0) or 0.0)
            if strike <= 0 or (bid <= 0 and ask <= 0):
                continue
            d = compute_option_delta(spot, strike, mins_left, iv, opt_type)
            out.append(
                OptionQuote(
                    symbol=str(getattr(row, "contractSymbol", "")),
                    option_type=opt_type,
                    strike=strike,
                    bid=round(bid, 3),
                    ask=round(ask, 3),
                    iv=round(iv, 4),
                    delta=round(d, 4),
                )
            )

    snap = ChainSnapshot(
        ts=now.isoformat(timespec="seconds"),
        underlying=symbol,
        expiry=expiry,
        spot=round(spot, 2),
        minutes_to_expiry=round(mins_left, 1),
        puts=puts,
        calls=calls,
        feed="yfinance",
        quote_ts=bar_dt.isoformat(timespec="seconds"),
        lag_min=round(lag_min, 1),
    )
    return snap, bars


def fetch_alpaca_snapshot(
    symbol: str = "SPY",
    *,
    now_et: dt.datetime | None = None,
) -> tuple[ChainSnapshot, pd.DataFrame]:
    """Fetch real-time 0DTE option chain + 1-min bars from Alpaca (equity/ETF options like SPY)."""
    import os

    from alpaca.data.historical.option import OptionHistoricalDataClient
    from alpaca.data.historical.stock import StockHistoricalDataClient
    from alpaca.data.requests import OptionChainRequest, StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from dotenv import load_dotenv

    load_dotenv()
    key = os.getenv("ALPACA_API_KEY")
    secret = os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        raise ZeroDteError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in .env for --feed alpaca")

    sym = symbol.upper().lstrip("^")
    if sym in ("SPX", "SPXW"):
        raise ZeroDteError("Alpaca does not support SPX index options; use --symbol SPY or --feed schwab")

    now = now_et or dt.datetime.now(ET)
    start_et = now.replace(hour=9, minute=30, second=0, microsecond=0)
    stock_client = StockHistoricalDataClient(key, secret)
    bar_resp = stock_client.get_stock_bars(
        StockBarsRequest(symbol_or_symbols=sym, timeframe=TimeFrame.Minute, start=start_et)
    )
    df = bar_resp.df
    if df.empty:
        raise ZeroDteError(f"no 1-min Alpaca bars returned for {sym}")
    if isinstance(df.index, pd.MultiIndex):
        df = df.xs(sym, level=0)
    bars = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})

    spot = float(bars["Close"].astype(float).iloc[-1])
    mins_left = minutes_to_close(now)
    exp = now.date()

    opt_client = OptionHistoricalDataClient(key, secret)
    raw_chain = opt_client.get_option_chain(
        OptionChainRequest(underlying_symbol=sym, expiration_date=exp)
    )
    if not raw_chain:
        raise ZeroDteError(f"no Alpaca 0DTE option chain returned for {sym} exp={exp}")

    puts: list[OptionQuote] = []
    calls: list[OptionQuote] = []
    for occ, snap_obj in raw_chain.items():
        q = getattr(snap_obj, "latest_quote", None)
        if q is None:
            continue
        bid = float(getattr(q, "bid_price", 0.0) or 0.0)
        ask = float(getattr(q, "ask_price", 0.0) or 0.0)
        if bid <= 0 and ask <= 0:
            continue
        # Parse OCC symbol tail: YYMMDD[C|P]SSSSSSSS
        opt_char = occ[-9]
        strike = int(occ[-8:]) / 1000.0
        opt_type: Literal["put", "call"] = "call" if opt_char == "C" else "put"
        greeks = getattr(snap_obj, "greeks", None)
        iv = float(getattr(snap_obj, "implied_volatility", 0.0) or 0.0)
        delta_val = getattr(greeks, "delta", None) if greeks is not None else None
        d = float(delta_val) if delta_val is not None else compute_option_delta(spot, strike, mins_left, iv, opt_type)
        target = calls if opt_type == "call" else puts
        target.append(
            OptionQuote(
                symbol=occ,
                option_type=opt_type,
                strike=strike,
                bid=round(bid, 3),
                ask=round(ask, 3),
                iv=round(iv, 4),
                delta=round(d, 4),
            )
        )

    bar_dt = bars.index[-1].to_pydatetime().astimezone(ET)
    snap = ChainSnapshot(
        ts=now.isoformat(timespec="seconds"),
        underlying=sym,
        expiry=exp.isoformat(),
        spot=round(spot, 2),
        minutes_to_expiry=round(mins_left, 1),
        puts=puts,
        calls=calls,
        feed="alpaca",
        quote_ts=bar_dt.isoformat(timespec="seconds"),
        lag_min=round(max(0.0, (now - bar_dt).total_seconds() / 60.0), 1),
    )
    return snap, bars


def fetch_schwab_snapshot(
    symbol: str = "$SPX",
    *,
    now_et: dt.datetime | None = None,
) -> tuple[ChainSnapshot, pd.DataFrame]:
    """Fetch real-time SPXW 0DTE option chain + 1-min bars from Schwab Market Data API."""
    import os

    from dotenv import load_dotenv

    load_dotenv()
    try:
        from schwab.auth import easy_client
        from schwab.client import Client
    except ImportError as exc:
        raise ZeroDteError("schwab-py not installed. Run `uv add schwab-py` after registering at developer.schwab.com") from exc

    key = os.getenv("SCHWAB_APP_KEY")
    secret = os.getenv("SCHWAB_APP_SECRET")
    callback = os.getenv("SCHWAB_CALLBACK_URL", "https://127.0.0.1:8182")
    token_path = os.getenv("SCHWAB_TOKEN_PATH", "registry/schwab_token.json")
    if not key or not secret:
        raise ZeroDteError("SCHWAB_APP_KEY and SCHWAB_APP_SECRET must be set in .env for --feed schwab")

    sym = "$SPX" if symbol.upper() in ("^SPX", "SPX", "$SPX") else symbol.upper()
    now = now_et or dt.datetime.now(ET)
    today = now.date()

    client = easy_client(api_key=key, app_secret=secret, callback_url=callback, token_path=token_path)
    hist_resp = client.get_price_history_every_minute(
        sym,
        start_datetime=now.replace(hour=9, minute=30, second=0, microsecond=0),
        end_datetime=now,
    )
    hist_resp.raise_for_status()
    candles = hist_resp.json().get("candles", [])
    if not candles:
        raise ZeroDteError(f"no Schwab 1-min candles returned for {sym}")
    bars = pd.DataFrame(
        [
            {
                "Datetime": dt.datetime.fromtimestamp(c["datetime"] / 1000.0, tz=ET),
                "Open": c["open"],
                "High": c["high"],
                "Low": c["low"],
                "Close": c["close"],
                "Volume": c.get("volume", 0),
            }
            for c in candles
        ]
    ).set_index("Datetime")

    chain_resp = client.get_option_chain(
        sym,
        contract_type=Client.Options.ContractType.ALL,
        strike_count=60,
        from_date=today,
        to_date=today,
    )
    chain_resp.raise_for_status()
    data = chain_resp.json()
    spot = float(data.get("underlyingPrice") or bars["Close"].iloc[-1])
    mins_left = minutes_to_close(now)

    puts: list[OptionQuote] = []
    calls: list[OptionQuote] = []
    for map_key, opt_type, out in (("putExpDateMap", "put", puts), ("callExpDateMap", "call", calls)):
        for _exp_key, strikes_map in (data.get(map_key) or {}).items():
            for _k_str, contracts in strikes_map.items():
                for c in contracts:
                    bid = float(c.get("bid") or 0.0)
                    ask = float(c.get("ask") or 0.0)
                    if bid <= 0 and ask <= 0:
                        continue
                    strike = float(c.get("strikePrice") or 0.0)
                    iv = float(c.get("volatility") or 0.0) / 100.0
                    delta = c.get("delta")
                    d = float(delta) if delta is not None and abs(float(delta)) <= 1.0 else compute_option_delta(spot, strike, mins_left, iv, opt_type)
                    out.append(
                        OptionQuote(
                            symbol=str(c.get("symbol", "")),
                            option_type=opt_type,
                            strike=strike,
                            bid=round(bid, 3),
                            ask=round(ask, 3),
                            iv=round(iv, 4),
                            delta=round(d, 4),
                        )
                    )

    bar_dt = bars.index[-1].to_pydatetime().astimezone(ET)
    snap = ChainSnapshot(
        ts=now.isoformat(timespec="seconds"),
        underlying=sym,
        expiry=today.isoformat(),
        spot=round(spot, 2),
        minutes_to_expiry=round(mins_left, 1),
        puts=puts,
        calls=calls,
        feed="schwab",
        quote_ts=bar_dt.isoformat(timespec="seconds"),
        lag_min=round(max(0.0, (now - bar_dt).total_seconds() / 60.0), 1),
    )
    return snap, bars


def fetch_snapshot(
    feed: str,
    symbol: str,
    *,
    now_et: dt.datetime | None = None,
) -> tuple[ChainSnapshot, pd.DataFrame]:
    if feed == "yfinance":
        return fetch_yfinance_snapshot(symbol, now_et=now_et)
    if feed == "alpaca":
        return fetch_alpaca_snapshot(symbol, now_et=now_et)
    if feed == "schwab":
        return fetch_schwab_snapshot(symbol, now_et=now_et)
    raise ZeroDteError(f"unknown feed {feed!r}; expected yfinance, alpaca, or schwab")


# --- Position Lifecycle & Mark-to-Market ----------------------------------------------------


def _quote_by_symbol(snap: ChainSnapshot) -> dict[str, OptionQuote]:
    return {q.symbol: q for q in (*snap.puts, *snap.calls)}


def open_shadow_position(
    strategy: StrategyName,
    legs: SpreadLegs,
    snap: ChainSnapshot,
    stop_mult: float | None,
    reason: str,
) -> ShadowPosition:
    entry_comm = round(legs.num_legs * COMMISSION_PER_LEG, 2)
    credit = legs.entry_credit
    max_loss = round(max(legs.width - credit, 0.0) * CONTRACT_MULT + entry_comm, 2)
    leg_map: dict[str, dict[str, Any]] = {}
    for role, q in (
        ("short_put", legs.short_put),
        ("long_put", legs.long_put),
        ("short_call", legs.short_call),
        ("long_call", legs.long_call),
    ):
        if q is not None:
            leg_map[role] = asdict(q)
    return ShadowPosition(
        pos_id=f"{strategy}-{uuid.uuid4().hex[:8]}",
        strategy=strategy,
        kind=legs.kind,
        underlying=snap.underlying,
        expiry=snap.expiry,
        opened_at=snap.ts,
        entry_spot=snap.spot,
        width=legs.width,
        num_legs=legs.num_legs,
        entry_credit=credit,
        entry_commission_usd=entry_comm,
        stop_mult=stop_mult,
        max_loss_usd=max_loss,
        legs=leg_map,
        reason=reason,
    )


def mark_position(
    pos: ShadowPosition,
    snap: ChainSnapshot,
    *,
    slippage_shock: float = DEFAULT_SLIPPAGE_SHOCK,
) -> tuple[ShadowPosition, str | None]:
    """Update mark-to-close debit (buy short at ask, sell long at bid) and trigger stop if breached."""
    if pos.status != "open":
        return pos, None

    qmap = _quote_by_symbol(snap)
    debit = 0.0
    spread_w = 0.0
    for short_role, long_role in (("short_put", "long_put"), ("short_call", "long_call")):
        if short_role in pos.legs and long_role in pos.legs:
            sq = qmap.get(pos.legs[short_role]["symbol"])
            lq = qmap.get(pos.legs[long_role]["symbol"])
            if sq is None or lq is None:
                return pos, None
            debit += sq.ask - lq.bid
            spread_w += (sq.ask - sq.bid) + (lq.ask - lq.bid)

    debit = round(max(0.0, debit), 4)
    pos.last_mark_debit = debit
    pos.max_adverse_debit = round(max(pos.max_adverse_debit, debit), 4)
    pos.last_spread_width = round(spread_w, 4)

    # Stop trigger: loss >= stop_mult * credit -> buyback debit >= (1 + stop_mult) * credit
    if pos.stop_mult is not None:
        stop_debit = pos.entry_credit * (1.0 + pos.stop_mult)
        if debit >= stop_debit:
            close_comm = round(pos.num_legs * COMMISSION_PER_LEG, 2)
            pos.status = "stopped"
            pos.closed_at = snap.ts
            pos.close_debit = debit
            pos.close_commission_usd = close_comm
            pos.pnl_usd = round((pos.entry_credit - debit) * CONTRACT_MULT - pos.entry_commission_usd - close_comm, 2)
            shocked_debit = debit + slippage_shock
            pos.shocked_pnl_usd = round(
                (pos.entry_credit - shocked_debit) * CONTRACT_MULT - pos.entry_commission_usd - close_comm, 2
            )
            return pos, "stop"

    return pos, None


def settle_position_at_expiry(pos: ShadowPosition, close_spot: float, ts: str) -> ShadowPosition:
    """Cash-settle open 0DTE spread at 16:00 ET close spot."""
    if pos.status != "open":
        return pos
    intrinsic = 0.0
    if "short_put" in pos.legs and "long_put" in pos.legs:
        sp_k = float(pos.legs["short_put"]["strike"])
        lp_k = float(pos.legs["long_put"]["strike"])
        intrinsic += max(0.0, sp_k - close_spot) - max(0.0, lp_k - close_spot)
    if "short_call" in pos.legs and "long_call" in pos.legs:
        sc_k = float(pos.legs["short_call"]["strike"])
        lc_k = float(pos.legs["long_call"]["strike"])
        intrinsic += max(0.0, close_spot - sc_k) - max(0.0, close_spot - lc_k)

    pos.status = "expired"
    pos.closed_at = ts
    pos.close_debit = round(intrinsic, 4)
    pos.close_commission_usd = 0.0  # cash-settled at expiry
    pos.pnl_usd = round((pos.entry_credit - intrinsic) * CONTRACT_MULT - pos.entry_commission_usd, 2)
    pos.shocked_pnl_usd = pos.pnl_usd
    return pos


# --- Ledger & Runner ------------------------------------------------------------------------


class ShadowLedger:
    def __init__(
        self,
        ledger_path: Path = DEFAULT_LEDGER_PATH,
        state_path: Path = DEFAULT_STATE_PATH,
    ) -> None:
        self.ledger_path = ledger_path
        self.state_path = state_path

    def append(self, event: str, payload: dict[str, Any]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        row = {"ts": dt.datetime.now(ET).isoformat(timespec="seconds"), "event": event, **payload}
        with self.ledger_path.open("a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")

    def load_positions(self) -> list[ShadowPosition]:
        if not self.state_path.exists():
            return []
        raw = json.loads(self.state_path.read_text())
        return [ShadowPosition(**item) for item in raw]

    def save_positions(self, positions: list[ShadowPosition]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps([asdict(p) for p in positions], indent=2, default=str))


def run_shadow_cycle(
    *,
    symbol: str = "^SPX",
    feed: str = "yfinance",
    width: float | None = None,
    max_entries_per_strategy: int = 2,
    cooldown_minutes: int = 45,
    ledger: ShadowLedger | None = None,
    now_et: dt.datetime | None = None,
) -> dict[str, Any]:
    """Run one 1-minute shadow cycle: fetch chain, mark/stop open spreads, evaluate new entries."""
    now = now_et or dt.datetime.now(ET)
    wing_width = width if width is not None else (50.0 if symbol.upper() in ("^SPX", "SPX", "$SPX") else 5.0)
    store = ledger or ShadowLedger()
    positions = store.load_positions()

    snap, bars = fetch_snapshot(feed, symbol, now_et=now)
    regime = evaluate_regime(bars)

    events: list[str] = []
    today_iso = now.date().isoformat()

    # 1. Mark & stop-check open positions (or settle after 16:00 ET)
    at_close = (now.hour > 16) or (now.hour == 16 and now.minute >= 0)
    for pos in positions:
        if pos.status != "open":
            continue
        if at_close or pos.expiry < today_iso:
            settle_position_at_expiry(pos, snap.spot, snap.ts)
            store.append("expire", asdict(pos))
            events.append(f"EXPIRE {pos.pos_id}: pnl=${pos.pnl_usd:+.2f}")
            continue
        _, evt = mark_position(pos, snap)
        if evt == "stop":
            store.append("stop", asdict(pos))
            events.append(
                f"STOP {pos.pos_id}: debit=${pos.close_debit:.2f} pnl=${pos.pnl_usd:+.2f} "
                f"(shocked=${pos.shocked_pnl_usd:+.2f})"
            )

    # 2. Evaluate new entries between 10:00 and 15:00 ET
    in_entry_window = (10, 0) <= (now.hour, now.minute) <= (15, 0)
    if in_entry_window and snap.expiry == today_iso:
        for strat, reason in regime.triggered:
            same_day = [p for p in positions if p.strategy == strat and p.expiry == today_iso]
            if len(same_day) >= max_entries_per_strategy:
                continue
            if same_day:
                last_open = dt.datetime.fromisoformat(same_day[-1].opened_at)
                if (now - last_open).total_seconds() < cooldown_minutes * 60:
                    continue
            kind, stop_mult = strategy_defaults(strat, regime.move_from_open_pct)
            legs = build_spread(snap, kind, width=wing_width)
            if legs is None:
                continue
            pos = open_shadow_position(strat, legs, snap, stop_mult, reason)
            positions.append(pos)
            store.append("open", asdict(pos))
            stop_txt = f"{int(stop_mult * 100)}%" if stop_mult is not None else "NONE"
            events.append(
                f"OPEN {pos.pos_id} [{strat}] {legs.describe()} credit=${pos.entry_credit:.2f} "
                f"stop={stop_txt} max_loss=${pos.max_loss_usd:.0f}"
            )

    store.save_positions(positions)
    open_pos = [p for p in positions if p.status == "open"]
    peak_margin = round(sum(p.max_loss_usd for p in open_pos), 2)

    summary = {
        "ts": snap.ts,
        "quote_ts": snap.quote_ts,
        "lag_min": snap.lag_min,
        "feed": snap.feed,
        "symbol": snap.underlying,
        "expiry": snap.expiry,
        "spot": snap.spot,
        "minutes_left": snap.minutes_to_expiry,
        "regime": asdict(regime),
        "open_count": len(open_pos),
        "open_margin_usd": peak_margin,
        "events": events,
    }
    store.append("tick", {"spot": snap.spot, "quote_ts": snap.quote_ts, "lag_min": snap.lag_min, "open_count": len(open_pos), "open_margin_usd": peak_margin, "events": events})
    return summary


def run_shadow_loop(
    *,
    symbol: str = "^SPX",
    feed: str = "yfinance",
    width: float | None = None,
    interval_sec: int = 60,
    max_cycles: int | None = None,
    ledger: ShadowLedger | None = None,
) -> None:
    """Poll every minute until 16:02 ET (or max_cycles reached)."""
    n = 0
    while True:
        n += 1
        now = dt.datetime.now(ET)
        try:
            res = run_shadow_cycle(symbol=symbol, feed=feed, width=width, ledger=ledger, now_et=now)
            print(render_cycle(res), flush=True)
        except Exception as exc:
            print(f"[{now.strftime('%H:%M:%S ET')}] error: {exc}", flush=True)
        if max_cycles is not None and n >= max_cycles:
            break
        if now.hour > 16 or (now.hour == 16 and now.minute >= 2):
            break
        time.sleep(interval_sec)


# --- Renderers ------------------------------------------------------------------------------


def render_cycle(res: dict[str, Any]) -> str:
    reg = res["regime"]
    trigs = ", ".join(s for s, _ in reg["triggered"]) or "none"
    lag = res.get("lag_min", 0.0)
    lag_txt = f" ({res.get('feed','?')}, lag {lag:.0f}m)" if lag > 1.5 else f" ({res.get('feed','?')}, live)"
    lines = [
        f"[{res['ts']}]{lag_txt} {res['symbol']} 0DTE ({res['expiry']}) spot={res['spot']:.2f} "
        f"({reg['move_from_open_pct']:+.2f}% vs open, range={reg['day_range_pct']:.2f}%, z={reg['zscore']:+.2f}) "
        f"| OR=[{reg['or_low']:.2f}, {reg['or_high']:.2f}] | triggers={trigs}",
        f"  Open shadow positions: {res['open_count']} | Concurrent margin: ${res['open_margin_usd']:,.0f}",
    ]
    for e in res["events"]:
        lines.append(f"  -> {e}")
    return "\n".join(lines)


def render_status(positions: list[ShadowPosition]) -> str:
    if not positions:
        return "No 0DTE shadow positions recorded yet. Run `trader zero-dte run --cycles 1`."
    open_p = [p for p in positions if p.status == "open"]
    closed_p = [p for p in positions if p.status != "open"]
    realized = sum(p.pnl_usd or 0.0 for p in closed_p)
    shocked = sum(p.shocked_pnl_usd or 0.0 for p in closed_p)
    open_margin = sum(p.max_loss_usd for p in open_p)
    lines = [
        f"0DTE Shadow Summary: {len(open_p)} open (${open_margin:,.0f} margin) | "
        f"{len(closed_p)} closed | Realized P&L: ${realized:+,.2f} (slippage-shocked: ${shocked:+,.2f})",
    ]
    for p in positions[-15:]:
        mark = f"mark=${p.last_mark_debit:.2f}" if p.last_mark_debit is not None else "mark=n/a"
        pnl = f"pnl=${p.pnl_usd:+.2f}" if p.pnl_usd is not None else mark
        stop = f"{int(p.stop_mult * 100)}%" if p.stop_mult is not None else "NONE"
        lines.append(
            f"  {p.pos_id:<22} {p.status:<7} {p.underlying} {p.expiry} {p.kind:<11} "
            f"cr=${p.entry_credit:.2f} stop={stop:<4} {pnl} (MAE=${p.max_adverse_debit:.2f})"
        )
    return "\n".join(lines)
