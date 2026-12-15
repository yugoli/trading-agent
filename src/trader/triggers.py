"""Plain-English trigger & execution-level inspector for live paper reports.

Answers two questions for every deployed strategy:
  - If LIVE (holding a position): what exit level/rule closes the trade?
  - If FLAT (not in a trade): why is it waiting, and what exact price/indicator/date triggers entry?
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd

from trader.bars import MARKET_TZ
from trader.cef import discount_series_for
from trader.strategies._calendar import is_trading_day, next_trading_day
from trader.strategies.orb import ENTRY_CUTOFF, EXIT_TIME, OPENING_RANGE_MINUTES, REWARD_MULTIPLE, SESSION_OPEN
from trader.strategies.rsi2_swing import EXIT_BARS, MAX_HOLD_SESSIONS, RSI_BARS, RSI_ENTRY_BELOW, TREND_BARS, _wilder_rsi
from trader.strategy import REGISTRY


@dataclass(frozen=True)
class TriggerSnapshot:
    state: str  # "LIVE" | "Watching" | "Idle today" | "Paused (trend)" | "Done for day" | "No data"
    current_price: float | None
    detail: str  # exact price/indicator/date level being watched or exit rule


def _last_close(bars: pd.DataFrame | None) -> float | None:
    if bars is None or bars.empty or "Close" not in bars.columns:
        return None
    val = bars["Close"].iloc[-1]
    return float(val) if pd.notna(val) else None


def _next_monday(today: dt.date) -> dt.date:
    days_ahead = (7 - today.weekday()) % 7 or 7
    cand = today + dt.timedelta(days=days_ahead)
    while not is_trading_day(pd.Timestamp(cand)):
        cand += dt.timedelta(days=1)
    return cand


def _next_last_trading_day_of_month(today: dt.date) -> dt.date:
    cur = today
    for _ in range(45):
        if is_trading_day(pd.Timestamp(cur)) and next_trading_day(pd.Timestamp(cur)).month != cur.month:
            return cur
        cur += dt.timedelta(days=1)
    return today


def _describe_orb(
    bars: pd.DataFrame | None,
    now_et: pd.Timestamp,
    is_open: bool,
    entry_price: float | None,
) -> TriggerSnapshot:
    price = _last_close(bars)
    if bars is None or bars.empty:
        return TriggerSnapshot("LIVE" if is_open else "Watching", price, "waiting for 5m opening-range bars (09:30-09:45 ET)")

    local = bars.tz_convert(MARKET_TZ) if bars.index.tz is not None else bars
    today_bars = local[local.index.date == now_et.date()]
    if today_bars.empty:
        if is_open:
            return TriggerSnapshot("LIVE", price, f"exits at {EXIT_TIME.strftime('%H:%M')} ET or range-low stop")
        return TriggerSnapshot("Watching", price, "waiting for today's 09:30-09:45 ET opening range")

    session_open = today_bars.index[0].normalize() + pd.Timedelta(hours=SESSION_OPEN.hour, minutes=SESSION_OPEN.minute)
    range_end = session_open + pd.Timedelta(minutes=OPENING_RANGE_MINUTES)
    opening = today_bars[today_bars.index < range_end]
    last_px = float(today_bars["Close"].iloc[-1])

    if opening.empty or now_et.time() < range_end.time():
        return TriggerSnapshot("Watching", last_px, "opening range forming (09:30-09:45 ET)")

    range_high = float(opening["High"].max())
    range_low = float(opening["Low"].min())
    height = range_high - range_low

    if is_open:
        anchor = entry_price if (entry_price is not None and entry_price > 0) else range_high
        target = anchor + REWARD_MULTIPLE * height
        return TriggerSnapshot(
            "LIVE",
            last_px,
            f"stop <= ${range_low:.2f}, target >= ${target:.2f}, or {EXIT_TIME.strftime('%H:%M')} ET close",
        )

    if now_et.time() >= ENTRY_CUTOFF:
        return TriggerSnapshot(
            "Done for day",
            last_px,
            f"entry window closed at {ENTRY_CUTOFF.strftime('%H:%M')} ET (needed 5m close > ${range_high:.2f})",
        )

    pct_away = (range_high / last_px - 1.0) * 100.0 if last_px > 0 else 0.0
    return TriggerSnapshot(
        "Watching",
        last_px,
        f"buy if 5m close > ${range_high:.2f} ({pct_away:+.1f}% away) before {ENTRY_CUTOFF.strftime('%H:%M')} ET",
    )


def _describe_monday_intraday(bars: pd.DataFrame | None, now_et: pd.Timestamp, is_open: bool) -> TriggerSnapshot:
    price = _last_close(bars)
    if is_open:
        return TriggerSnapshot("LIVE", price, "holding Monday intraday; exits at 15:50 ET")
    if now_et.weekday() != 0:
        nxt = _next_monday(now_et.date())
        return TriggerSnapshot("Idle today", price, f"Mondays only (next entry: Mon {nxt.strftime('%b %d')})")
    if now_et.time() >= dt.time(15, 50):
        return TriggerSnapshot("Done for day", price, "Monday exit window passed (15:50 ET)")
    return TriggerSnapshot("Watching", price, "enters on Monday open bar, exits 15:50 ET")


def _describe_turn_of_month(bars: pd.DataFrame | None, now_et: pd.Timestamp, is_open: bool) -> TriggerSnapshot:
    price = _last_close(bars)
    if is_open:
        return TriggerSnapshot("LIVE", price, "exits after 3rd trading day of month")
    nxt = _next_last_trading_day_of_month(now_et.date())
    return TriggerSnapshot(
        "Idle today" if nxt != now_et.date() else "Watching",
        price,
        f"enters on last trading day of month (next: {nxt.strftime('%b %d')})",
    )


def _describe_rsi2_swing(bars: pd.DataFrame | None, is_open: bool) -> TriggerSnapshot:
    price = _last_close(bars)
    if bars is None or len(bars) < TREND_BARS:
        return TriggerSnapshot("LIVE" if is_open else "Watching", price, "buy when Close > SMA200 & RSI(2) < 10")
    close = bars["Close"]
    last_px = float(close.iloc[-1])
    sma200 = float(close.rolling(TREND_BARS).mean().iloc[-1])
    sma5 = float(close.rolling(EXIT_BARS).mean().iloc[-1])
    rsi2 = float(_wilder_rsi(close, RSI_BARS).iloc[-1])

    if is_open:
        return TriggerSnapshot(
            "LIVE",
            last_px,
            f"exits when Close > SMA5 (${sma5:.2f}) or {MAX_HOLD_SESSIONS}d time stop",
        )
    if last_px <= sma200:
        return TriggerSnapshot(
            "Paused (trend)",
            last_px,
            f"below SMA200 (${sma200:.2f}); needs Close > ${sma200:.2f} & RSI(2) < {RSI_ENTRY_BELOW:g} (now {rsi2:.1f})",
        )
    return TriggerSnapshot(
        "Watching",
        last_px,
        f"buy when RSI(2) < {RSI_ENTRY_BELOW:g} (now {rsi2:.1f}; uptrend OK > SMA200 ${sma200:.2f})",
    )


def _describe_cef_discount(symbol: str, bars: pd.DataFrame | None, is_open: bool) -> TriggerSnapshot:
    price = _last_close(bars)
    try:
        disc = discount_series_for(symbol)
    except Exception:
        disc = pd.Series(dtype=float)

    if len(disc) < 252:
        if is_open:
            return TriggerSnapshot("LIVE", price, "exits when NAV discount z >= 0.0 or 60d stop")
        return TriggerSnapshot("Watching", price, "buy when NAV discount z < -2.0 & discount < -2.0%")

    latest_disc = float(disc.iloc[-1])
    tail = disc.iloc[-252:]
    std = float(tail.std(ddof=1))
    z = (latest_disc - float(tail.mean())) / std if std > 0 else 0.0

    if is_open:
        return TriggerSnapshot(
            "LIVE",
            price,
            f"exits when z >= 0.0 (now z={z:+.2f}, disc={latest_disc:+.1%}) or 60d stop",
        )
    return TriggerSnapshot(
        "Watching",
        price,
        f"buy when z < -2.0 & disc < -2.0% (now z={z:+.2f}, disc={latest_disc:+.1%})",
    )


def describe_trigger(
    strategy: str,
    symbol: str,
    bars: pd.DataFrame | None,
    *,
    now: pd.Timestamp | None = None,
    is_open: bool = False,
    entry_price: float | None = None,
) -> TriggerSnapshot:
    """Return current execution state, latest price, and plain-English trigger level."""
    now_et = (now or pd.Timestamp.now(tz=MARKET_TZ))
    if now_et.tzinfo is None:
        now_et = now_et.tz_localize(MARKET_TZ)
    else:
        now_et = now_et.tz_convert(MARKET_TZ)

    if strategy == "orb":
        return _describe_orb(bars, now_et, is_open, entry_price)
    if strategy == "monday_intraday":
        return _describe_monday_intraday(bars, now_et, is_open)
    if strategy == "turn_of_month":
        return _describe_turn_of_month(bars, now_et, is_open)
    if strategy == "rsi2_swing":
        return _describe_rsi2_swing(bars, is_open)
    if strategy == "cef_discount":
        return _describe_cef_discount(symbol, bars, is_open)

    spec = REGISTRY.get(strategy)
    price = _last_close(bars)
    tf = spec.timeframe if spec else "?"
    sess = spec.session if spec else "rth"
    if is_open:
        return TriggerSnapshot("LIVE", price, f"holding ({tf}, {sess}); exits on strategy signal")
    return TriggerSnapshot("Watching", price, f"waiting for {strategy} entry signal ({tf}, {sess})")
