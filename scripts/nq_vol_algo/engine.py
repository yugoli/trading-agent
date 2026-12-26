"""Exact causal simulator for the NQ intraday volatility / unusual-move trend strategy.

Adapted to Alpaca SIP 1-minute ETF proxy bars (QQQ, SPY, DIA, IWM) with explicit
assumptions logged and toggleable switches for reproduction, stress testing,
ablations, and principled improvements.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

# Author's static constants (fitted 2010-2013 for reading, 2014-2024 for risk)
DEFAULT_CONSTANTS = {
    "past_div": 0.75558678,
    "hour_div": 0.25026528,
    "gap_div": 0.48004015,
    "last_div": 0.63601787,
    "reading_div": 2.22543885,
    "risk_div": 0.02684018,
    "fact_cap": 4.0,
    "exit_offset": 1.5,
    "risk_mult_min": 0.4,
    "risk_mult_max": 2.5,
    "stop_usd": 500.0,
    "risk_unit_usd": 500.0,
}

# Approximate futures-to-ETF price multipliers for MNQ/MES/MYM/M2K tick & micro-unit equivalence
ETF_TO_FUTURES_SCALE = {
    "QQQ": (40.0, 2.0, 0.25),   # NQ ~ 40 * QQQ, MNQ = $2/pt, tick = 0.25 pt
    "SPY": (10.0, 5.0, 0.25),   # ES ~ 10 * SPY, MES = $5/pt, tick = 0.25 pt
    "DIA": (100.0, 0.5, 1.0),   # YM ~ 100 * DIA, MYM = $0.50/pt, tick = 1.0 pt
    "IWM": (10.0, 5.0, 0.10),   # RTY ~ 10 * IWM, M2K = $5/pt, tick = 0.10 pt
}


@dataclass
class SessionDay:
    """One RTH trading session represented on the exact 390-minute grid 09:30..15:59 ET."""

    date: dt.date
    open_arr: np.ndarray      # shape (390,)
    high_arr: np.ndarray      # shape (390,)
    low_arr: np.ndarray       # shape (390,)
    close_arr: np.ndarray     # shape (390,)
    vol_arr: np.ndarray       # shape (390,)
    vwap_arr: np.ndarray      # shape (390,)
    traded_minutes: int       # count of minutes with actual bar in 09:30..15:59
    day_open: float           # 09:30 open
    day_close: float          # 15:59 close (16:00 ET close)
    day_high: float
    day_low: float
    is_full_session: bool     # traded_minutes >= 385


@dataclass
class StrategyConfig:
    """All knobs for reproduction, stress tests, ablations, and principled improvements."""

    symbol: str = "QQQ"
    # Constants
    past_div: float = DEFAULT_CONSTANTS["past_div"]
    hour_div: float = DEFAULT_CONSTANTS["hour_div"]
    gap_div: float = DEFAULT_CONSTANTS["gap_div"]
    last_div: float = DEFAULT_CONSTANTS["last_div"]
    reading_div: float = DEFAULT_CONSTANTS["reading_div"]
    risk_div: float = DEFAULT_CONSTANTS["risk_div"]
    fact_cap: float = DEFAULT_CONSTANTS["fact_cap"]
    exit_offset: float = DEFAULT_CONSTANTS["exit_offset"]
    risk_mult_min: float = DEFAULT_CONSTANTS["risk_mult_min"]
    risk_mult_max: float = DEFAULT_CONSTANTS["risk_mult_max"]
    stop_usd: float = DEFAULT_CONSTANTS["stop_usd"]
    risk_unit_usd: float = DEFAULT_CONSTANTS["risk_unit_usd"]

    # Look & alignment convention
    # "bar_start": look on 09:45..15:45 bar close (indices 15,20,...,375), fill next bar open (16,21,...,376)
    # "clock_end": look at 09:45..15:45 clock time = prior bar close (indices 14,19,...,374), fill at 09:45..15:45 open (15,20,...,375)
    look_convention: Literal["bar_start", "clock_end"] = "bar_start"
    last_entry_minute_idx: int = 330  # 15:00 ET (09:30 + 330 min = 15:00)
    first_entry_minute_idx: int = 15  # 09:45 ET (09:30 + 15 min = 09:45)
    eod_exit_minute_idx: int = 385    # 15:55 candle close

    # Sizing mode
    # "fractional": exact continuous dollar-risk sizing (author's fractional micros)
    # "whole_mnq": rounded to integer MNQ-equivalent micros (min 1)
    # "whole_shares": rounded to integer ETF shares (min 1)
    sizing_mode: Literal["fractional", "whole_mnq", "whole_shares"] = "fractional"

    # Cost & execution stress
    # "bps_rt": round-trip bps of 9:30 close (author's split-contract version: 0.5 bps)
    # "mnq_fixed": $1.22 round-trip per MNQ-equivalent micro
    cost_mode: Literal["bps_rt", "mnq_fixed"] = "bps_rt"
    cost_bps_rt: float = 0.5          # 0.5 bp round-trip (split-contract version)
    mnq_rt_usd: float = 1.22          # $1.22 round-trip per MNQ
    cost_mult: float = 1.0            # 2.0 for 2x cost stress
    slippage_ticks: float = 0.0       # NQ-equivalent ticks per fill (each side)
    slippage_bps_side: float = 0.0    # fixed bps per fill (each side), e.g., spread
    latency_minutes: int = 0          # +1 for 1-minute signal delay

    # Ablation switches
    use_past: bool = True
    use_hour: bool = True
    use_gap: bool = True
    use_last: bool = True
    allow_adds: bool = True
    qualified_adds_only: bool = False  # if True, only add when reading >= 0 & beyond usual move
    use_risk_scaling: bool = True
    fixed_reading_frac: float | None = None  # e.g., 1.0 or 2/3 for fixed fractional sizing
    use_reading_exit: bool = True
    use_stop_exit: bool = True
    entry_reading_min: float = 0.0
    profit_target_r: float | None = None     # e.g., 1.0 or 2.0
    trailing_giveback_r: float | None = None # exit if unrealized PnL drops X*R from MFE (dollar-based)
    mfe_giveback_trigger_r: float | None = None  # activate giveback exit only once MFE >= trigger_r
    mfe_giveback_pct: float | None = None    # exit if unrealized PnL <= (1 - pct) * MFE

    # Principled improvement filters
    min_risk: float | None = None     # skip entry if risk < min_risk
    max_risk: float | None = None     # skip entry if risk > max_risk
    vwap_trend_filter: bool = False   # require price on trend side of session VWAP at entry
    or_breakout_filter: bool = False  # require price beyond first 15m (09:30-09:44) high/low at entry
    vol_expansion_filter: bool = False # require intraday range / usual_range or prior vol condition
    side_filter: Literal["both", "long", "short"] = "both"

    # Walk-forward dynamic constants (optional dict keyed by year -> constants dict)
    constants_by_year: dict[int, dict[str, float]] = field(default_factory=dict)


@dataclass
class TradeRecord:
    date: dt.date
    side: int                # +1 long, -1 short
    entry_min: int           # minute index (0=09:30) of fill
    exit_min: int            # minute index of exit
    entry_price: float       # weighted avg entry price (incl. adds, after slippage)
    exit_price: float        # exit fill price (after slippage)
    initial_size: float      # shares (or fractional equivalent)
    final_size: float        # total shares incl. adds
    initial_mnq: float       # MNQ-equivalent units
    final_mnq: float         # MNQ-equivalent units incl. adds
    n_adds: int
    exit_reason: str         # "reading", "stop", "eod", "target", "trail"
    gross_pnl: float
    costs: float
    net_pnl: float
    entry_reading: float
    entry_risk: float
    usual_range: float
    one_r_pts: float
    mfe_usd: float           # max favorable excursion ($) over trade lifetime
    mae_usd: float           # max adverse excursion ($) over trade lifetime (<= 0)


def load_sessions(
    symbol: str,
    cache_dir: Path = Path("data/cache/etf_1m"),
    start_date: dt.date | None = None,
    end_date: dt.date | None = None,
) -> list[SessionDay]:
    """Load cached Alpaca SIP 1m bars and build exact 390-minute RTH sessions."""
    path = cache_dir / f"{symbol.upper()}_1m_sip.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing cached bars: {path}")
    data = np.load(path)
    ts_raw = data["ts_ns"]
    unit = "ns" if int(ts_raw[0]) > 10**17 else "us"
    ts_utc = pd.to_datetime(ts_raw, unit=unit, utc=True)
    ts_et = ts_utc.tz_convert("America/New_York")

    mins = ts_et.hour * 60 + ts_et.minute
    # Keep 09:30..15:59 ET (390 1-min bars where timestamp = minute start)
    rth_mask = (mins >= 9 * 60 + 30) & (mins <= 15 * 60 + 59)
    ts_et = ts_et[rth_mask]
    m_idx = (mins[rth_mask] - (9 * 60 + 30)).to_numpy(dtype=np.int32)
    dates = ts_et.date

    opens = data["open"][rth_mask]
    highs = data["high"][rth_mask]
    lows = data["low"][rth_mask]
    closes = data["close"][rth_mask]
    vols = data["volume"][rth_mask]
    vwaps = data["vwap"][rth_mask]

    # Group contiguous slices by date
    # dates is numpy array of datetime.date objects (sorted)
    change_idx = np.flatnonzero(dates[1:] != dates[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [len(dates)]))

    sessions: list[SessionDay] = []
    for s, e in zip(starts, ends):
        d: dt.date = dates[s]
        if d.weekday() >= 5:
            continue
        if start_date and d < start_date:
            continue
        if end_date and d > end_date:
            continue

        sl_m = m_idx[s:e]
        o_arr = np.full(390, np.nan, dtype=np.float64)
        h_arr = np.full(390, np.nan, dtype=np.float64)
        l_arr = np.full(390, np.nan, dtype=np.float64)
        c_arr = np.full(390, np.nan, dtype=np.float64)
        v_arr = np.zeros(390, dtype=np.float64)
        vw_arr = np.full(390, np.nan, dtype=np.float64)

        o_arr[sl_m] = opens[s:e]
        h_arr[sl_m] = highs[s:e]
        l_arr[sl_m] = lows[s:e]
        c_arr[sl_m] = closes[s:e]
        v_arr[sl_m] = vols[s:e]
        vw_arr[sl_m] = vwaps[s:e]

        traded_minutes = int(np.sum(~np.isnan(c_arr)))
        if traded_minutes == 0:
            continue

        # Spec: "no-trade minute repeats last close"
        # First valid bar initializes leading NaNs if 09:30 missing
        first_valid = int(np.flatnonzero(~np.isnan(c_arr))[0])
        if first_valid > 0:
            fill_p = o_arr[first_valid]
            o_arr[:first_valid] = fill_p
            h_arr[:first_valid] = fill_p
            l_arr[:first_valid] = fill_p
            c_arr[:first_valid] = fill_p
            vw_arr[:first_valid] = fill_p

        last_c = c_arr[first_valid]
        for i in range(first_valid + 1, 390):
            if np.isnan(c_arr[i]):
                o_arr[i] = last_c
                h_arr[i] = last_c
                l_arr[i] = last_c
                c_arr[i] = last_c
                vw_arr[i] = last_c
            else:
                last_c = c_arr[i]
                if np.isnan(vw_arr[i]):
                    vw_arr[i] = c_arr[i]

        sessions.append(
            SessionDay(
                date=d,
                open_arr=o_arr,
                high_arr=h_arr,
                low_arr=l_arr,
                close_arr=c_arr,
                vol_arr=v_arr,
                vwap_arr=vw_arr,
                traded_minutes=traded_minutes,
                day_open=float(o_arr[0]),
                day_close=float(c_arr[389]),
                day_high=float(np.max(h_arr)),
                day_low=float(np.min(l_arr)),
                is_full_session=(traded_minutes >= 385),
            )
        )
    return sessions


def precompute_yardsticks(sessions: list[SessionDay]) -> dict[int, dict]:
    """Precompute causal pre-open yardsticks for each session index i >= 14.

    Spec:
      - Prior 14 sessions (including half days, which still count in history).
      - Skip day if prior 14 sessions span >45 calendar days, last session >5 days old,
        or session itself is not full (<385 traded min).
      - Usual range = avg of (9:30-16:00 high-low)/open * today's open.
      - Usual move/minute = avg |close - open|/open for that minute of day.
    """
    n = len(sessions)
    range_pcts = np.array([(s.day_high - s.day_low) / s.day_open for s in sessions], dtype=np.float64)
    abs_move_pcts = np.vstack([np.abs(s.close_arr - s.day_open) / s.day_open for s in sessions])

    yardsticks: dict[int, dict] = {}
    for i in range(14, n):
        cur = sessions[i]
        prev = sessions[i - 1]
        win_start = sessions[i - 14]
        span_days = (prev.date - win_start.date).days
        gap_days = (cur.date - prev.date).days
        eligible = (
            cur.is_full_session
            and span_days <= 45
            and gap_days <= 5
            and cur.day_open > 0
        )
        avg_range_pct = float(np.mean(range_pcts[i - 14 : i]))
        usual_range = avg_range_pct * cur.day_open
        usual_move_pct = np.mean(abs_move_pcts[i - 14 : i], axis=0)  # shape (390,)
        yardsticks[i] = {
            "eligible": eligible,
            "avg_range_pct": avg_range_pct,
            "usual_range": usual_range,
            "usual_move_pts": usual_move_pct * cur.day_open,
            "usual_move_pct": usual_move_pct,
            "last_open": prev.day_open,
            "last_close": prev.day_close,
        }
    return yardsticks


def compute_day_signals(
    sess: SessionDay,
    y: dict,
    cfg: StrategyConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute minute-by-minute (390,) Past, Hour, Gap, Last, Reading_long, Risk arrays."""
    c_map = cfg.constants_by_year.get(sess.date.year, {})
    past_div = c_map.get("past_div", cfg.past_div)
    hour_div = c_map.get("hour_div", cfg.hour_div)
    gap_div = c_map.get("gap_div", cfg.gap_div)
    last_div = c_map.get("last_div", cfg.last_div)
    reading_div = c_map.get("reading_div", cfg.reading_div)
    risk_div = c_map.get("risk_div", cfg.risk_div)
    cap = cfg.fact_cap

    day_open = sess.day_open
    usual_range = y["usual_range"]
    usual_move_pts = y["usual_move_pts"]
    closes = sess.close_arr

    # 1. Past: excess beyond usual move, signed
    signed_move = closes - day_open
    abs_move = np.abs(signed_move)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(usual_move_pts > 0, abs_move / usual_move_pts - 1.0, 0.0)
    past_raw = np.where(abs_move > usual_move_pts, np.sign(signed_move) * ratio, 0.0)
    past = np.clip(past_raw / past_div, -cap, cap) if cfg.use_past else np.zeros(390)

    # 2. Hour: (price - close 60 min earlier) / usual_range (before 10:30 use open instead)
    ref_60 = np.empty(390, dtype=np.float64)
    ref_60[:60] = day_open          # indices 0..59 = 09:30..10:29 -> use today's open
    ref_60[60:] = closes[:-60]      # indices 60..389 = 10:30..15:59 -> close 60 min earlier
    hour_raw = (closes - ref_60) / usual_range
    hour = np.clip(hour_raw / hour_div, -cap, cap) if cfg.use_hour else np.zeros(390)

    # 3. Gap: (today's open - last close) / usual_range
    gap_val = float(np.clip(((day_open - y["last_close"]) / usual_range) / gap_div, -cap, cap)) if cfg.use_gap else 0.0
    gap = np.full(390, gap_val, dtype=np.float64)

    # 4. Last: -(last close - last open) / usual_range
    last_val = float(np.clip((-(y["last_close"] - y["last_open"]) / usual_range) / last_div, -cap, cap)) if cfg.use_last else 0.0
    last = np.full(390, last_val, dtype=np.float64)

    # Normalize divisor if facts are ablated? Wait: in ablation we keep reading_div fixed
    # so we test exact contribution of dropping a fact without re-tuning!
    reading_long = (past + hour + gap + last) / reading_div

    # 5. Risk: RMS of 1-min close changes, last 30 min (before 10:00, since 9:30) / usual_range / risk_div
    diffs = np.diff(closes)
    csq_c2c = np.concatenate(([0.0], np.cumsum(diffs * diffs)))  # length 390; csq_c2c[m] = sum_{k=1..m} (c[k]-c[k-1])^2
    idx_m = np.arange(1, 390)
    win = np.minimum(idx_m, 30)
    mean_sq = (csq_c2c[idx_m] - csq_c2c[idx_m - win]) / win
    risk = np.empty(390, dtype=np.float64)
    risk[0] = abs(closes[0] - day_open) / usual_range / risk_div
    risk[1:] = np.sqrt(mean_sq) / usual_range / risk_div

    return past, hour, gap, last, reading_long, risk


def _fill_slippage_frac(symbol: str, price: float, cfg: StrategyConfig) -> float:
    """Return fractional slippage per fill (one side) combining NQ-equiv ticks + fixed bps."""
    frac = cfg.slippage_bps_side / 10_000.0
    if cfg.slippage_ticks != 0.0:
        scale, _, tick_pts = ETF_TO_FUTURES_SCALE.get(symbol.upper(), (40.0, 2.0, 0.25))
        # 1 futures tick in ETF price terms = tick_pts / scale
        frac += (cfg.slippage_ticks * (tick_pts / scale)) / price
    return frac


def _cost_for_trade(
    symbol: str,
    shares_traded_one_way: float,
    day_open_close_ref: float,
    cfg: StrategyConfig,
    mnq_equiv_units: float,
) -> float:
    """Round-trip transaction cost in USD for a position of `shares_traded_one_way`."""
    if cfg.cost_mode == "mnq_fixed":
        base = mnq_equiv_units * cfg.mnq_rt_usd
    else:
        # Split-contract version: 0.5 bp of 9:30 close (ref) round-trip
        notional = shares_traded_one_way * day_open_close_ref
        base = notional * (cfg.cost_bps_rt / 10_000.0)
    return base * cfg.cost_mult


def _target_size(
    reading_side: float,
    risk_val: float,
    full_shares: float,
    shares_per_mnq: float,
    cfg: StrategyConfig,
) -> float:
    """Compute target position size in ETF shares."""
    if cfg.fixed_reading_frac is not None:
        r_frac = cfg.fixed_reading_frac
    else:
        if reading_side < 1.0:
            r_frac = 1.0 / 3.0
        elif reading_side < 2.0:
            r_frac = 2.0 / 3.0
        else:
            r_frac = 1.0

    if cfg.use_risk_scaling:
        rm = float(np.clip(1.0 / max(risk_val, 1e-9), cfg.risk_mult_min, cfg.risk_mult_max))
    else:
        rm = 1.0

    raw_shares = full_shares * r_frac * rm
    if cfg.sizing_mode == "fractional":
        return raw_shares
    elif cfg.sizing_mode == "whole_mnq":
        mnq = max(1, int(np.floor(raw_shares / shares_per_mnq + 0.5)))
        return mnq * shares_per_mnq
    else:
        return float(max(1, int(np.floor(raw_shares + 0.5))))


def run_backtest(
    sessions: list[SessionDay],
    yardsticks: dict[int, dict],
    cfg: StrategyConfig,
    start_date: dt.date | None = None,
    end_date: dt.date | None = None,
) -> tuple[list[TradeRecord], pd.Series]:
    """Run exact minute-by-minute causal simulation across sessions.

    Returns (trades, daily_pnl_series indexed by eligible trading dates).
    """
    fut_scale, fut_mult, _ = ETF_TO_FUTURES_SCALE.get(cfg.symbol.upper(), (40.0, 2.0, 0.25))
    trades: list[TradeRecord] = []
    daily_pnl: dict[dt.date, float] = {}

    # Determine look bar indices
    # bar_start: look on 09:45..15:45 bar close -> indices 15,20,...,375; fill at next bar open (+1 + latency)
    # clock_end: look on 09:44..15:44 bar close -> indices 14,19,...,374; fill at 09:45..15:45 open (+1 + latency)
    offset = 0 if cfg.look_convention == "bar_start" else -1
    look_bars = set(range(15 + offset, 376 + offset, 5))
    first_entry_bar = cfg.first_entry_minute_idx + offset
    last_entry_bar = cfg.last_entry_minute_idx + offset
    eod_bar = cfg.eod_exit_minute_idx  # 385 = 15:55 candle close

    for idx in range(14, len(sessions)):
        sess = sessions[idx]
        if start_date and sess.date < start_date:
            continue
        if end_date and sess.date > end_date:
            continue
        y = yardsticks[idx]
        if not y["eligible"]:
            continue

        day_pnl = 0.0
        usual_range = y["usual_range"]
        if usual_range <= 0:
            daily_pnl[sess.date] = 0.0
            continue

        one_r_pts = usual_range / 4.0
        full_shares = cfg.risk_unit_usd / one_r_pts
        # 1 MNQ notional = fut_mult * fut_scale * day_open -> shares_per_mnq = fut_mult * fut_scale
        # Wait: check! If NQ = 40 * QQQ and 1 MNQ = $2/pt on NQ, then 1 MNQ moves $2 * 40 = $80 per $1 move in QQQ!
        # That equals 80 shares of QQQ! Check Aug 20 2025: 1 MNQ = 2 * 23426 = $46,852; QQQ ~ $565 -> 82.9 shares!
        shares_per_mnq = fut_mult * fut_scale

        _, _, _, _, reading_long, risk_arr = compute_day_signals(sess, y, cfg)
        usual_move_pts = y["usual_move_pts"]
        opens = sess.open_arr
        highs = sess.high_arr
        lows = sess.low_arr
        closes = sess.close_arr
        day_open = sess.day_open
        ref_930_close = float(closes[0])

        # Optional trend-day indicators (causal!)
        cum_vwap = None
        if cfg.vwap_trend_filter:
            pv = np.cumsum(sess.vwap_arr * sess.vol_arr)
            vv = np.cumsum(sess.vol_arr)
            cum_vwap = np.where(vv > 0, pv / vv, closes)
        or_high = float(np.max(highs[:15]))  # 09:30..09:44 (observable by 09:45)
        or_low = float(np.min(lows[:15]))

        # Position state
        pos_side = 0            # 0 flat, +1 long, -1 short
        pos_shares = 0.0
        pos_avg_entry = 0.0
        pos_entry_min = -1
        pos_init_shares = 0.0
        pos_n_adds = 0
        pos_entry_reading = 0.0
        pos_entry_risk = 0.0
        pos_mfe = 0.0
        pos_mae = 0.0
        pos_costs_open = 0.0    # we book full round-trip cost upon close for exactness

        locked_side = 0         # +1 or -1 if locked out until a non-qualifying look

        # Pending order scheduled for execution at `pending_exec_min` open
        pending_action: str | None = None   # "enter", "add", "exit_reading"
        pending_exec_min: int = -1
        pending_side: int = 0
        pending_target_shares: float = 0.0
        pending_reading: float = 0.0
        pending_risk: float = 0.0

        def _close_trade(exit_min: int, exit_price_raw: float, reason: str, apply_slip: bool = True) -> None:
            nonlocal pos_side, pos_shares, pos_avg_entry, pos_entry_min, pos_init_shares
            nonlocal pos_n_adds, pos_mfe, pos_mae, day_pnl, locked_side
            slip_f = _fill_slippage_frac(cfg.symbol, exit_price_raw, cfg) if apply_slip else 0.0
            exit_px = exit_price_raw * (1.0 - pos_side * slip_f)
            gross = pos_side * pos_shares * (exit_px - pos_avg_entry)
            mnq_total = pos_shares / shares_per_mnq
            cost = _cost_for_trade(cfg.symbol, pos_shares, ref_930_close, cfg, mnq_total)
            net = gross - cost
            day_pnl += net
            trades.append(
                TradeRecord(
                    date=sess.date,
                    side=pos_side,
                    entry_min=pos_entry_min,
                    exit_min=exit_min,
                    entry_price=pos_avg_entry,
                    exit_price=exit_px,
                    initial_size=pos_init_shares,
                    final_size=pos_shares,
                    initial_mnq=pos_init_shares / shares_per_mnq,
                    final_mnq=mnq_total,
                    n_adds=pos_n_adds,
                    exit_reason=reason,
                    gross_pnl=gross,
                    costs=cost,
                    net_pnl=net,
                    entry_reading=pos_entry_reading,
                    entry_risk=pos_entry_risk,
                    usual_range=usual_range,
                    one_r_pts=one_r_pts,
                    mfe_usd=pos_mfe,
                    mae_usd=pos_mae,
                )
            )
            locked_side = pos_side
            pos_side = 0
            pos_shares = 0.0
            pos_avg_entry = 0.0
            pos_entry_min = -1
            pos_init_shares = 0.0
            pos_n_adds = 0
            pos_mfe = 0.0
            pos_mae = 0.0

        for m in range(0, eod_bar + 1):
            # 1. Execute any pending order at open[m]
            if pending_action is not None and m == pending_exec_min:
                o_px = float(opens[m])
                slip_f = _fill_slippage_frac(cfg.symbol, o_px, cfg)
                if pending_action == "exit_reading" and pos_side != 0:
                    _close_trade(m, o_px, "reading", apply_slip=True)
                elif pending_action == "exit_trail" and pos_side != 0:
                    _close_trade(m, o_px, "trail", apply_slip=True)
                elif pending_action == "flip" and pos_side != 0:
                    _close_trade(m, o_px, "reading", apply_slip=True)
                    fill_px = o_px * (1.0 + pending_side * slip_f)
                    pos_side = pending_side
                    pos_shares = pending_target_shares
                    pos_avg_entry = fill_px
                    pos_entry_min = m
                    pos_init_shares = pending_target_shares
                    pos_n_adds = 0
                    pos_entry_reading = pending_reading
                    pos_entry_risk = pending_risk
                    pos_mfe = 0.0
                    pos_mae = 0.0
                elif pending_action == "enter" and pos_side == 0:
                    fill_px = o_px * (1.0 + pending_side * slip_f)
                    pos_side = pending_side
                    pos_shares = pending_target_shares
                    pos_avg_entry = fill_px
                    pos_entry_min = m
                    pos_init_shares = pending_target_shares
                    pos_n_adds = 0
                    pos_entry_reading = pending_reading
                    pos_entry_risk = pending_risk
                    pos_mfe = 0.0
                    pos_mae = 0.0
                elif pending_action == "add" and pos_side == pending_side and pending_target_shares > pos_shares + 1e-9:
                    add_qty = pending_target_shares - pos_shares
                    fill_px = o_px * (1.0 + pos_side * slip_f)
                    pos_avg_entry = (pos_avg_entry * pos_shares + fill_px * add_qty) / pending_target_shares
                    pos_shares = pending_target_shares
                    pos_n_adds += 1
                pending_action = None
                pending_exec_min = -1

            # 2. Intrabar stop / target / trail checks on minute m (from entry minute onward)
            if pos_side != 0:
                hi = float(highs[m])
                lo = float(lows[m])
                op = float(opens[m])

                # Update MFE / MAE conservatively (adverse check first on same bar)
                fav_px = hi if pos_side == 1 else lo
                adv_px = lo if pos_side == 1 else hi
                fav_usd = pos_side * pos_shares * (fav_px - pos_avg_entry)
                adv_usd = pos_side * pos_shares * (adv_px - pos_avg_entry)

                exited_intrabar = False
                # (b) Whole trade incl. adds down $500
                if cfg.use_stop_exit:
                    stop_dist = cfg.stop_usd / pos_shares
                    if pos_side == 1:
                        stop_px = pos_avg_entry - stop_dist
                        if lo <= stop_px:
                            fill_px = min(op, stop_px)
                            pos_mae = min(pos_mae, pos_side * pos_shares * (fill_px - pos_avg_entry))
                            _close_trade(m, fill_px, "stop", apply_slip=True)
                            pending_action = None
                            exited_intrabar = True
                    else:
                        stop_px = pos_avg_entry + stop_dist
                        if hi >= stop_px:
                            fill_px = max(op, stop_px)
                            pos_mae = min(pos_mae, pos_side * pos_shares * (fill_px - pos_avg_entry))
                            _close_trade(m, fill_px, "stop", apply_slip=True)
                            pending_action = None
                            exited_intrabar = True

                if not exited_intrabar:
                    # Profit target check (ablation)
                    if cfg.profit_target_r is not None:
                        tgt_usd = cfg.profit_target_r * cfg.risk_unit_usd
                        if fav_usd >= tgt_usd:
                            tgt_dist = tgt_usd / pos_shares
                            tgt_px = pos_avg_entry + pos_side * tgt_dist
                            fill_px = max(op, tgt_px) if pos_side == 1 else min(op, tgt_px)
                            pos_mfe = max(pos_mfe, tgt_usd)
                            _close_trade(m, fill_px, "target", apply_slip=True)
                            pending_action = None
                            exited_intrabar = True

                if not exited_intrabar:
                    # Update MFE / MAE
                    pos_mfe = max(pos_mfe, fav_usd)
                    pos_mae = min(pos_mae, adv_usd)

                    # Trailing giveback stop (checked on close of minute m -> scheduled for m+1 open, causal)
                    cur_close_usd = pos_side * pos_shares * (float(closes[m]) - pos_avg_entry)
                    if pending_action is None and m < eod_bar:
                        if cfg.trailing_giveback_r is not None:
                            gb_usd = cfg.trailing_giveback_r * cfg.risk_unit_usd
                            if pos_mfe >= gb_usd and (pos_mfe - cur_close_usd) >= gb_usd:
                                pending_action = "exit_trail"
                                pending_exec_min = m + 1
                        elif cfg.mfe_giveback_trigger_r is not None and cfg.mfe_giveback_pct is not None:
                            trig_usd = cfg.mfe_giveback_trigger_r * cfg.risk_unit_usd
                            if pos_mfe >= trig_usd and cur_close_usd <= pos_mfe * (1.0 - cfg.mfe_giveback_pct):
                                pending_action = "exit_trail"
                                pending_exec_min = m + 1

            # 3. EOD exit at close of 15:55 candle
            if m == eod_bar:
                if pos_side != 0:
                    _close_trade(m, float(closes[m]), "eod", apply_slip=True)
                break

            # 4. Signal look every 5 minutes
            if m in look_bars and pending_action is None:
                px = float(closes[m])
                rl = float(reading_long[m])
                rk = float(risk_arr[m])
                um = float(usual_move_pts[m])
                exit_line = rk - cfg.exit_offset
                exec_m = m + 1 + cfg.latency_minutes
                if exec_m > eod_bar:
                    continue

                # Determine which side (if any) qualifies for entry at this look
                cand_side = 0
                if px - day_open > um:
                    cand_side = 1
                elif day_open - px > um:
                    cand_side = -1

                cand_reading = cand_side * rl if cand_side != 0 else -999.0
                cand_qualifies = (
                    cand_side != 0
                    and cand_reading >= cfg.entry_reading_min
                    and cand_reading >= exit_line
                )

                # Update lockout: if locked_side would NOT qualify at this look, unlock it
                if locked_side != 0:
                    locked_still_qualifies = (cand_side == locked_side) and cand_qualifies
                    if not locked_still_qualifies:
                        locked_side = 0

                if pos_side != 0:
                    held_reading = pos_side * rl
                    # (a) Reading exit (with immediate flip if opposite side qualifies)
                    if cfg.use_reading_exit and held_reading < exit_line:
                        if (
                            first_entry_bar <= m <= last_entry_bar
                            and cand_side == -pos_side
                            and cand_qualifies
                            and (cfg.side_filter == "both" or (cfg.side_filter == "long" and cand_side == 1) or (cfg.side_filter == "short" and cand_side == -1))
                            and (cfg.min_risk is None or rk >= cfg.min_risk)
                            and (cfg.max_risk is None or rk <= cfg.max_risk)
                        ):
                            pending_action = "flip"
                            pending_exec_min = exec_m
                            pending_side = cand_side
                            pending_target_shares = _target_size(cand_reading, rk, full_shares, shares_per_mnq, cfg)
                            pending_reading = cand_reading
                            pending_risk = rk
                        else:
                            pending_action = "exit_reading"
                            pending_exec_min = exec_m
                    elif cfg.allow_adds:
                        add_ok = True
                        if cfg.qualified_adds_only:
                            add_ok = (cand_side == pos_side) and cand_qualifies
                        if add_ok:
                            tgt = _target_size(held_reading, rk, full_shares, shares_per_mnq, cfg)
                            if tgt > pos_shares + 1e-9:
                                pending_action = "add"
                                pending_exec_min = exec_m
                                pending_side = pos_side
                                pending_target_shares = tgt
                else:
                    # Flat: check entry up to last_entry_bar
                    if first_entry_bar <= m <= last_entry_bar and cand_qualifies and cand_side != locked_side:
                        # Optional principled filters
                        if cfg.side_filter == "long" and cand_side != 1:
                            continue
                        if cfg.side_filter == "short" and cand_side != -1:
                            continue
                        if cfg.min_risk is not None and rk < cfg.min_risk:
                            continue
                        if cfg.max_risk is not None and rk > cfg.max_risk:
                            continue
                        if cfg.vwap_trend_filter and cum_vwap is not None:
                            if cand_side == 1 and px <= float(cum_vwap[m]):
                                continue
                            if cand_side == -1 and px >= float(cum_vwap[m]):
                                continue
                        if cfg.or_breakout_filter:
                            if cand_side == 1 and px <= or_high:
                                continue
                            if cand_side == -1 and px >= or_low:
                                continue

                        tgt = _target_size(cand_reading, rk, full_shares, shares_per_mnq, cfg)
                        pending_action = "enter"
                        pending_exec_min = exec_m
                        pending_side = cand_side
                        pending_target_shares = tgt
                        pending_reading = cand_reading
                        pending_risk = rk

        daily_pnl[sess.date] = day_pnl

    pnl_series = pd.Series(daily_pnl, dtype=np.float64).sort_index()
    return trades, pnl_series


def fit_constants(
    sessions: list[SessionDay],
    yardsticks: dict[int, dict],
    start_date: dt.date,
    end_date: dt.date,
    look_convention: Literal["bar_start", "clock_end"] = "bar_start",
) -> dict[str, float]:
    """Fit standardization constants (std/RMS of raw facts & risk) strictly on [start_date, end_date].

    Mirrors author's calibration: each raw fact divided by its sample std (or RMS) across
    5-min looks, sum of capped facts divided by its std, and raw 1m-diff RMS / usual_range
    divided by its median/mean so Risk = 1 is ordinary.
    """
    offset = 0 if look_convention == "bar_start" else -1
    look_idx = np.arange(15 + offset, 376 + offset, 5)

    pasts, hours, gaps, lasts, risks = [], [], [], [], []
    for i in range(14, len(sessions)):
        s = sessions[i]
        if s.date < start_date or s.date > end_date:
            continue
        y = yardsticks[i]
        if not y["eligible"] or y["usual_range"] <= 0:
            continue
        ur = y["usual_range"]
        um = y["usual_move_pts"]
        c = s.close_arr
        do = s.day_open

        sm = c[look_idx] - do
        am = np.abs(sm)
        um_l = um[look_idx]
        p_raw = np.where((um_l > 0) & (am > um_l), np.sign(sm) * (am / np.where(um_l > 0, um_l, 1.0) - 1.0), 0.0)

        ref_60 = np.empty(390)
        ref_60[:60] = do
        ref_60[60:] = c[:-60]
        h_raw = (c[look_idx] - ref_60[look_idx]) / ur
        g_raw = np.full(len(look_idx), (do - y["last_close"]) / ur)
        l_raw = np.full(len(look_idx), -(y["last_close"] - y["last_open"]) / ur)

        diffs = np.diff(c)
        csq = np.cumsum(np.concatenate(([0.0], diffs * diffs)))
        rk_raw = np.array([np.sqrt((csq[m] - csq[m - min(m, 30)]) / min(m, 30)) / ur for m in look_idx])

        pasts.append(p_raw)
        hours.append(h_raw)
        gaps.append(g_raw)
        lasts.append(l_raw)
        risks.append(rk_raw)

    pa = np.concatenate(pasts)
    ha = np.concatenate(hours)
    ga = np.concatenate(gaps)
    la = np.concatenate(lasts)
    ra = np.concatenate(risks)

    # Note: for Past, nonzero values or all values? Let's use std across all looks (standard z-score)
    past_div = float(np.std(pa, ddof=1))
    hour_div = float(np.std(ha, ddof=1))
    gap_div = float(np.std(ga, ddof=1))
    last_div = float(np.std(la, ddof=1))
    raw_sum = (
        np.clip(pa / past_div, -4.0, 4.0)
        + np.clip(ha / hour_div, -4.0, 4.0)
        + np.clip(ga / gap_div, -4.0, 4.0)
        + np.clip(la / last_div, -4.0, 4.0)
    )
    reading_div = float(np.std(raw_sum, ddof=1))
    risk_div = float(np.median(ra))
    return {
        "past_div": past_div,
        "hour_div": hour_div,
        "gap_div": gap_div,
        "last_div": last_div,
        "reading_div": reading_div,
        "risk_div": risk_div,
    }
