"""Small-cap & BDC VRP options wheel: modeled daily mark-to-market backtester, live scanner & shadow ledger.

Targets the retail capacity sweet spot ($10-$40/sh profitable small-caps & BDCs, $1k-$4k collateral/ct)
where institutional covered-call ETFs and vol desks cannot scale. Enforces strict gates before selling:
  1. VRP gate: IV > 20d realized vol AND VIX/VIX3M <= 1.0 (contango)
  2. Zero earnings exposure across the short-option window
  3. Liquidity gate on live chains: OI >= 200 and bid-ask <= 8% of mid (limit-at-mid only)
  4. Early profit harvest: 50% credit TP or close inside 7 DTE when profitable

Read-only on broker: `plan` never submits orders.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trader.options_condor import (
    CONTRACT_MULT,
    DEFAULT_RATE,
    call_delta,
    call_price,
    put_delta,
    put_price,
    realized_vol,
    smile_vol,
    vol_filter_ok,
)
from trader.strategies._calendar import is_trading_day

WHEEL_LEDGER_PATH = Path("registry/wheel_ledger.jsonl")

DEFAULT_MIN_PRICE = 10.0
DEFAULT_MAX_PRICE = 40.0
DEFAULT_MIN_DTE = 25
DEFAULT_MAX_DTE = 45
DEFAULT_TARGET_DTE = 35
DEFAULT_PUT_DELTA = 0.25
DEFAULT_CALL_DELTA = 0.25
DEFAULT_TP_FRAC = 0.50
DEFAULT_MIN_OI = 200
DEFAULT_MAX_SPREAD_PCT = 8.0


class WheelError(ValueError):
    pass


# --- Strike grid & monthly expiry helpers ----------------------------------------------------


def strike_step(spot: float) -> float:
    if spot <= 25.0:
        return 0.5
    if spot <= 50.0:
        return 1.0
    if spot <= 100.0:
        return 2.5
    return 5.0


def synthetic_strikes(spot: float) -> list[float]:
    step = strike_step(spot)
    lo = max(step, math.floor((spot * 0.70) / step) * step)
    hi = math.ceil((spot * 1.30) / step) * step
    count = int(round((hi - lo) / step)) + 1
    return [round(lo + i * step, 2) for i in range(count)]


def _third_friday(year: int, month: int) -> dt.date:
    first = dt.date(year, month, 1)
    # weekday(): Mon=0 .. Fri=4
    first_friday = first + dt.timedelta(days=(4 - first.weekday()) % 7)
    exp = first_friday + dt.timedelta(days=14)
    while not is_trading_day(pd.Timestamp(exp)):
        exp -= dt.timedelta(days=1)
    return exp


def next_monthly_expiry(today: dt.date, min_dte: int = DEFAULT_MIN_DTE, max_dte: int = DEFAULT_MAX_DTE) -> dt.date:
    """Return the standard 3rd-Friday monthly expiry inside [min_dte, max_dte] (or first >= min_dte)."""
    year, month = today.year, today.month
    first_ge: dt.date | None = None
    for _ in range(6):
        cand = _third_friday(year, month)
        dte = (cand - today).days
        if min_dte <= dte <= max_dte:
            return cand
        if dte >= min_dte and first_ge is None:
            first_ge = cand
        month += 1
        if month > 12:
            month = 1
            year += 1
    return first_ge or _third_friday(year, month)


def _has_earnings_in_window(
    earnings_dates: set[dt.date] | None,
    start: dt.date,
    end: dt.date,
) -> bool:
    if not earnings_dates:
        return False
    return any(start <= d <= end for d in earnings_dates)


# --- Single-trade CSP planning --------------------------------------------------------------


@dataclass(frozen=True)
class WheelPutPlan:
    symbol: str
    expiry: str
    dte: int
    spot: float
    strike: float
    collateral_usd: float
    iv: float
    rv_20d: float | None
    vrp_pts: float | None
    put_delta: float
    model_credit: float
    ann_yield_pct: float
    take_profit_debit: float
    vix_3m_ratio: float | None
    term_shape: str
    earnings_in_window: bool
    vol_ok: bool
    skip_reasons: tuple[str, ...]


def plan_wheel_put(
    symbol: str,
    expiry: str,
    spot: float,
    iv: float,
    rv_20d: float | None,
    dte_days: int,
    strikes: Sequence[float],
    *,
    target_put_delta: float = DEFAULT_PUT_DELTA,
    take_profit_frac: float = DEFAULT_TP_FRAC,
    min_price: float = DEFAULT_MIN_PRICE,
    max_price: float = DEFAULT_MAX_PRICE,
    put_skew: float = 1.0,
    call_skew: float = 0.5,
    vix_3m_ratio: float | None = None,
    max_vix_3m_ratio: float = 1.0,
    term_shape: str = "",
    earnings_in_window: bool = False,
) -> WheelPutPlan:
    if spot <= 0 or iv <= 0 or dte_days <= 0:
        raise WheelError(f"spot, iv, dte_days must be positive; got {spot}, {iv}, {dte_days}")
    puts = sorted({float(k) for k in strikes if 0 < float(k) < spot})
    if not puts:
        raise WheelError(f"no OTM put strikes below spot {spot:.2f}")

    t = dte_days / 365.0
    vol_fn = lambda k: smile_vol(iv, spot, k, put_skew=put_skew, call_skew=call_skew)
    pd_abs = lambda k: abs(put_delta(spot, k, t, vol_fn(k), DEFAULT_RATE))
    strike = min(puts, key=lambda k: (abs(pd_abs(k) - target_put_delta), -k))

    credit = max(0.0, put_price(spot, strike, t, vol_fn(strike), DEFAULT_RATE))
    delta_abs = pd_abs(strike)
    collateral = strike * CONTRACT_MULT
    ann_yield = (credit / strike) * (365.0 / dte_days) * 100.0 if strike > 0 else 0.0
    tp_debit = round(credit * (1.0 - take_profit_frac), 2)
    vrp_pts = round((iv - rv_20d) * 100.0, 2) if rv_20d is not None else None
    v_ok = vol_filter_ok(rv_20d, iv, vix_3m_ratio=vix_3m_ratio, max_vix_3m_ratio=max_vix_3m_ratio)

    reasons: list[str] = []
    if spot < min_price or spot > max_price:
        reasons.append(f"spot ${spot:.2f} outside [${min_price:g}, ${max_price:g}]")
    if rv_20d is None:
        reasons.append("missing 20d RV")
    elif rv_20d > iv:
        reasons.append(f"RV {rv_20d * 100:.1f}% > IV {iv * 100:.1f}%")
    if vix_3m_ratio is not None and vix_3m_ratio > max_vix_3m_ratio:
        reasons.append(f"VIX/VIX3M {vix_3m_ratio:.3f} > {max_vix_3m_ratio:.2f}")
    if earnings_in_window:
        reasons.append("earnings inside expiry window")

    return WheelPutPlan(
        symbol=symbol.upper(),
        expiry=expiry,
        dte=dte_days,
        spot=round(spot, 2),
        strike=round(strike, 2),
        collateral_usd=round(collateral, 2),
        iv=round(iv, 4),
        rv_20d=round(rv_20d, 4) if rv_20d is not None else None,
        vrp_pts=vrp_pts,
        put_delta=round(delta_abs, 3),
        model_credit=round(credit, 3),
        ann_yield_pct=round(ann_yield, 2),
        take_profit_debit=tp_debit,
        vix_3m_ratio=round(vix_3m_ratio, 4) if vix_3m_ratio is not None else None,
        term_shape=term_shape,
        earnings_in_window=earnings_in_window,
        vol_ok=v_ok,
        skip_reasons=tuple(reasons),
    )


# --- Modeled daily mark-to-market wheel backtest --------------------------------------------


@dataclass(frozen=True)
class WheelBacktestResult:
    symbol: str
    start: str
    end: str
    collateral_usd: float
    wheel_return_pct: float
    wheel_ann_pct: float
    wheel_sharpe: float
    wheel_max_dd_pct: float
    bh_return_pct: float
    bh_ann_pct: float
    bh_sharpe: float
    bh_max_dd_pct: float
    csp_cycles: int
    cc_cycles: int
    assignments: int
    called_away: int
    early_tp_closes: int
    skipped_vol: int
    skipped_earnings: int
    win_rate_pct: float
    total_premium_usd: float
    net_pnl_usd: float
    yearly_pnl_usd: dict[int, float]


def _equity_metrics(equity: np.ndarray, dates: pd.DatetimeIndex) -> tuple[float, float, float, float]:
    """Return (total_ret_pct, ann_ret_pct, daily_sharpe, max_dd_pct)."""
    if len(equity) < 2 or equity[0] <= 0:
        return 0.0, 0.0, 0.0, 0.0
    total_ret = (equity[-1] / equity[0] - 1.0) * 100.0
    span_yrs = max((dates[-1] - dates[0]).days / 365.25, 0.25)
    ann_ret = ((max(equity[-1], 1e-9) / equity[0]) ** (1.0 / span_yrs) - 1.0) * 100.0
    daily = pd.Series(equity).pct_change().dropna()
    sd = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    sharpe = float(math.sqrt(252.0) * daily.mean() / sd) if sd > 0 else 0.0
    peaks = np.maximum.accumulate(equity)
    dd = (equity / np.maximum(peaks, 1e-9) - 1.0) * 100.0
    max_dd = float(dd.min()) if len(dd) else 0.0
    return total_ret, ann_ret, sharpe, max_dd


def _causal_atm_iv(
    close_vals: np.ndarray,
    i: int,
    vix_vals: np.ndarray | None,
    iv_premium: float,
) -> float:
    rv60 = realized_vol(close_vals[: i + 1], window=min(60, i))
    base = rv60 if rv60 is not None else 0.25
    iv = base * (1.0 + iv_premium)
    if vix_vals is not None and not math.isnan(vix_vals[i]):
        win = vix_vals[max(0, i - 59) : i + 1]
        win = win[~np.isnan(win)]
        if len(win) >= 5 and float(win.mean()) > 0:
            iv *= float(vix_vals[i]) / float(win.mean())
    return float(min(1.50, max(0.15, iv)))


def backtest_wheel(
    closes: pd.Series,
    *,
    symbol: str = "SYM",
    vix: pd.Series | None = None,
    vix_3m_ratio: pd.Series | None = None,
    iv_series: pd.Series | None = None,
    earnings_dates: set[dt.date] | None = None,
    target_put_delta: float = DEFAULT_PUT_DELTA,
    target_call_delta: float = DEFAULT_CALL_DELTA,
    target_dte: int = DEFAULT_TARGET_DTE,
    take_profit_frac: float = DEFAULT_TP_FRAC,
    close_dte: int = 7,
    iv_premium: float = 0.05,
    max_vix_3m_ratio: float = 1.0,
    put_skew: float = 1.0,
    call_skew: float = 0.5,
    slip_per_leg: float = 0.05,
    commission_per_leg: float = 0.65,
) -> WheelBacktestResult:
    """Modeled daily mark-to-market wheel backtest (100% cash-secured, 1 contract) vs Buy & Hold."""
    s = closes.dropna().sort_index()
    start_idx = 25
    if len(s) < start_idx + 20:
        raise WheelError(f"need at least {start_idx + 20} daily bars for {symbol}, got {len(s)}")

    dates = pd.DatetimeIndex(s.index)
    close_vals = s.to_numpy(dtype=float)

    vix_vals = vix.reindex(dates).ffill().to_numpy(dtype=float) if vix is not None else None
    ratio_vals = vix_3m_ratio.reindex(dates).ffill().to_numpy(dtype=float) if vix_3m_ratio is not None else None
    iv_vals = iv_series.reindex(dates).ffill().to_numpy(dtype=float) if iv_series is not None else None

    init_capital = round(float(close_vals[start_idx]) * CONTRACT_MULT, 2)
    cash = init_capital
    shares = 0
    cost_basis = 0.0

    # Open short option state
    opt_kind: str | None = None  # "put" | "call" | None
    opt_strike = 0.0
    opt_exp: dt.date | None = None
    opt_credit = 0.0  # per share after entry slip
    opt_open_cash_flow = 0.0

    csp_cycles = 0
    cc_cycles = 0
    assignments = 0
    called_away = 0
    early_tp_closes = 0
    skipped_vol = 0
    skipped_earnings = 0
    total_premium = 0.0
    cycle_pnls: list[float] = []

    mtm_equity: list[float] = []
    mtm_dates: list[pd.Timestamp] = []

    for i in range(start_idx, len(dates)):
        today = dates[i].date()
        spot = float(close_vals[i])
        rv20 = realized_vol(close_vals[: i + 1], window=20)
        if iv_vals is not None and not math.isnan(iv_vals[i]) and iv_vals[i] > 0:
            iv = float(iv_vals[i])
        else:
            iv = _causal_atm_iv(close_vals, i, vix_vals, iv_premium)
        r_val = float(ratio_vals[i]) if (ratio_vals is not None and not math.isnan(ratio_vals[i])) else None

        # 1) Manage open option
        opt_mark = 0.0
        if opt_kind is not None and opt_exp is not None:
            rem_days = (opt_exp - today).days
            if rem_days <= 0:
                if opt_kind == "put":
                    if spot < opt_strike:
                        shares = CONTRACT_MULT
                        cash -= opt_strike * CONTRACT_MULT
                        cost_basis = opt_strike
                        assignments += 1
                        cycle_pnls.append(opt_open_cash_flow - max(opt_strike - spot, 0.0) * CONTRACT_MULT)
                    else:
                        cycle_pnls.append(opt_open_cash_flow)
                else:  # short call
                    if spot > opt_strike:
                        cash += opt_strike * CONTRACT_MULT
                        shares = 0
                        called_away += 1
                        cycle_pnls.append(opt_open_cash_flow - max(spot - opt_strike, 0.0) * CONTRACT_MULT)
                    else:
                        cycle_pnls.append(opt_open_cash_flow)
                opt_kind = None
                opt_exp = None
            else:
                t_rem = rem_days / 365.0
                k_vol = smile_vol(iv, spot, opt_strike, put_skew=put_skew, call_skew=call_skew)
                val = (
                    put_price(spot, opt_strike, t_rem, k_vol, DEFAULT_RATE)
                    if opt_kind == "put"
                    else call_price(spot, opt_strike, t_rem, k_vol, DEFAULT_RATE)
                )
                tp_hit = val <= opt_credit * (1.0 - take_profit_frac)
                dte_hit = rem_days <= close_dte and val < opt_credit
                if tp_hit or dte_hit:
                    close_debit = (val + slip_per_leg) * CONTRACT_MULT + commission_per_leg
                    cash -= close_debit
                    cycle_pnls.append(opt_open_cash_flow - close_debit)
                    early_tp_closes += 1
                    opt_kind = None
                    opt_exp = None
                else:
                    opt_mark = val

        # 2) Open new CSP or CC if flat option and enough remaining history
        if opt_kind is None and i < len(dates) - 5:
            exp_target = today + dt.timedelta(days=target_dte)
            exp_date = exp_target
            while not is_trading_day(pd.Timestamp(exp_date)):
                exp_date -= dt.timedelta(days=1)
            dte = (exp_date - today).days
            if dte >= 10:
                if _has_earnings_in_window(earnings_dates, today, exp_date):
                    skipped_earnings += 1
                elif shares == 0:
                    if not vol_filter_ok(rv20, iv, vix_3m_ratio=r_val, max_vix_3m_ratio=max_vix_3m_ratio):
                        skipped_vol += 1
                    else:
                        strikes = [k for k in synthetic_strikes(spot) if 0 < k < spot and k * CONTRACT_MULT <= max(cash, init_capital)]
                        if strikes:
                            t = dte / 365.0
                            chosen_k = min(
                                strikes,
                                key=lambda k: (
                                    abs(abs(put_delta(spot, k, t, smile_vol(iv, spot, k, put_skew=put_skew, call_skew=call_skew), DEFAULT_RATE)) - target_put_delta),
                                    -k,
                                ),
                            )
                            model_px = put_price(
                                spot,
                                chosen_k,
                                t,
                                smile_vol(iv, spot, chosen_k, put_skew=put_skew, call_skew=call_skew),
                                DEFAULT_RATE,
                            )
                            net_credit = max(0.0, model_px - slip_per_leg)
                            gross_usd = net_credit * CONTRACT_MULT - commission_per_leg
                            if gross_usd >= 5.0:
                                cash += gross_usd
                                total_premium += gross_usd
                                opt_kind = "put"
                                opt_strike = chosen_k
                                opt_exp = exp_date
                                opt_credit = net_credit
                                opt_open_cash_flow = gross_usd
                                opt_mark = model_px
                                csp_cycles += 1
                else:  # shares == CONTRACT_MULT -> sell covered call
                    floor_k = max(spot, cost_basis)
                    strikes = [k for k in synthetic_strikes(spot) if k >= floor_k]
                    if not strikes:
                        strikes = [k for k in synthetic_strikes(max(spot, cost_basis)) if k >= cost_basis]
                    if strikes:
                        t = dte / 365.0
                        if spot >= cost_basis:
                            chosen_k = min(
                                strikes,
                                key=lambda k: (
                                    abs(call_delta(spot, k, t, smile_vol(iv, spot, k, put_skew=put_skew, call_skew=call_skew), DEFAULT_RATE) - target_call_delta),
                                    k,
                                ),
                            )
                        else:
                            chosen_k = min(strikes)
                        model_px = call_price(
                            spot,
                            chosen_k,
                            t,
                            smile_vol(iv, spot, chosen_k, put_skew=put_skew, call_skew=call_skew),
                            DEFAULT_RATE,
                        )
                        net_credit = max(0.0, model_px - slip_per_leg)
                        gross_usd = net_credit * CONTRACT_MULT - commission_per_leg
                        if gross_usd >= 5.0:
                            cash += gross_usd
                            total_premium += gross_usd
                            opt_kind = "call"
                            opt_strike = chosen_k
                            opt_exp = exp_date
                            opt_credit = net_credit
                            opt_open_cash_flow = gross_usd
                            opt_mark = model_px
                            cc_cycles += 1

        eq = cash + shares * spot - opt_mark * CONTRACT_MULT
        mtm_equity.append(eq)
        mtm_dates.append(dates[i])

    eq_arr = np.asarray(mtm_equity, dtype=float)
    dt_idx = pd.DatetimeIndex(mtm_dates)
    bh_arr = close_vals[start_idx:] * CONTRACT_MULT

    w_ret, w_ann, w_sr, w_dd = _equity_metrics(eq_arr, dt_idx)
    b_ret, b_ann, b_sr, b_dd = _equity_metrics(bh_arr, dt_idx)
    win_rate = 100.0 * sum(1 for p in cycle_pnls if p > 0) / len(cycle_pnls) if cycle_pnls else 0.0

    yearly: dict[int, float] = {}
    eq_series = pd.Series(eq_arr, index=dt_idx)
    prev_val = init_capital
    for yr, grp in eq_series.groupby(eq_series.index.year):
        end_val = float(grp.iloc[-1])
        yearly[int(yr)] = round(end_val - prev_val, 2)
        prev_val = end_val

    return WheelBacktestResult(
        symbol=symbol.upper(),
        start=str(dt_idx[0].date()),
        end=str(dt_idx[-1].date()),
        collateral_usd=init_capital,
        wheel_return_pct=round(w_ret, 2),
        wheel_ann_pct=round(w_ann, 2),
        wheel_sharpe=round(w_sr, 2),
        wheel_max_dd_pct=round(w_dd, 2),
        bh_return_pct=round(b_ret, 2),
        bh_ann_pct=round(b_ann, 2),
        bh_sharpe=round(b_sr, 2),
        bh_max_dd_pct=round(b_dd, 2),
        csp_cycles=csp_cycles,
        cc_cycles=cc_cycles,
        assignments=assignments,
        called_away=called_away,
        early_tp_closes=early_tp_closes,
        skipped_vol=skipped_vol,
        skipped_earnings=skipped_earnings,
        win_rate_pct=round(win_rate, 1),
        total_premium_usd=round(total_premium, 2),
        net_pnl_usd=round(float(eq_arr[-1] - init_capital), 2),
        yearly_pnl_usd=yearly,
    )


# --- Live Yahoo option-chain scanner --------------------------------------------------------


@dataclass(frozen=True)
class WheelScanRow:
    symbol: str
    spot: float
    expiry: str
    dte: int
    strike: float
    collateral_usd: float
    delta: float
    bid: float
    ask: float
    mid: float
    spread_pct: float
    oi: int
    volume: int
    iv_pct: float
    rv20_pct: float
    vrp_pts: float
    ann_yield_pct: float
    earnings_in_window: bool
    passed: bool
    fail_reasons: tuple[str, ...]


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else int(f)
    except (TypeError, ValueError):
        return default


def scan_wheel_candidates(
    symbols: Sequence[str],
    *,
    min_price: float = DEFAULT_MIN_PRICE,
    max_price: float = DEFAULT_MAX_PRICE,
    min_dte: int = DEFAULT_MIN_DTE,
    max_dte: int = DEFAULT_MAX_DTE,
    target_put_delta: float = DEFAULT_PUT_DELTA,
    min_oi: int = DEFAULT_MIN_OI,
    max_spread_pct: float = DEFAULT_MAX_SPREAD_PCT,
    vix_3m_ratio: float | None = None,
    max_vix_3m_ratio: float = 1.0,
) -> tuple[list[WheelScanRow], list[str]]:
    """Scan live Yahoo option chains for cash-secured put candidates meeting VRP/spread/OI/earnings gates."""
    import yfinance as yf

    today = dt.date.today()
    rows: list[WheelScanRow] = []
    warnings: list[str] = []
    term_ok = vix_3m_ratio is None or vix_3m_ratio <= max_vix_3m_ratio

    for raw_sym in dict.fromkeys(s.upper().strip() for s in symbols if s.strip()):
        try:
            tk = yf.Ticker(raw_sym)
            hist = tk.history(period="3mo", auto_adjust=True)
            if hist is None or hist.empty or len(hist) < 22:
                warnings.append(f"{raw_sym}: insufficient price history")
                continue
            closes = hist["Close"].dropna().to_list()
            spot = float(closes[-1])
            if spot < min_price or spot > max_price:
                continue
            rv20 = realized_vol(closes, window=20)
            if rv20 is None:
                warnings.append(f"{raw_sym}: could not compute 20d RV")
                continue

            expiries = getattr(tk, "options", None) or ()
            eligible: list[tuple[int, str]] = []
            for exp_s in expiries:
                try:
                    dte = (dt.date.fromisoformat(exp_s) - today).days
                except ValueError:
                    continue
                if min_dte <= dte <= max_dte:
                    eligible.append((dte, exp_s))
            if not eligible:
                warnings.append(f"{raw_sym}: no expiry in {min_dte}-{max_dte} DTE")
                continue
            # Choose expiry closest to midpoint (35 DTE default)
            mid_dte = (min_dte + max_dte) / 2.0
            dte, exp_str = min(eligible, key=lambda pair: abs(pair[0] - mid_dte))
            exp_date = dt.date.fromisoformat(exp_str)

            puts = tk.option_chain(exp_str).puts
            if puts is None or puts.empty:
                warnings.append(f"{raw_sym}: empty put chain for {exp_str}")
                continue

            # Earnings check
            earn_dates: set[dt.date] = set()
            try:
                ed_df = tk.get_earnings_dates(limit=8)
                if ed_df is not None and not ed_df.empty:
                    for stamp in ed_df.index:
                        earn_dates.add(pd.Timestamp(stamp).date())
            except Exception:
                pass
            earn_in_win = _has_earnings_in_window(earn_dates, today, exp_date)

            t = dte / 365.0
            best: tuple[float, dict[str, Any]] | None = None
            for _, r in puts.iterrows():
                k = _safe_float(r.get("strike"))
                if k <= 0 or k >= spot:
                    continue
                iv = _safe_float(r.get("impliedVolatility"))
                if iv <= 0.01:
                    continue
                d_abs = abs(put_delta(spot, k, t, iv, DEFAULT_RATE))
                diff = abs(d_abs - target_put_delta)
                if best is None or diff < best[0]:
                    bid = _safe_float(r.get("bid"))
                    ask = _safe_float(r.get("ask"))
                    mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else _safe_float(r.get("lastPrice"))
                    best = (
                        diff,
                        {
                            "strike": k,
                            "delta": d_abs,
                            "bid": bid,
                            "ask": ask,
                            "mid": mid,
                            "oi": _safe_int(r.get("openInterest")),
                            "vol": _safe_int(r.get("volume")),
                            "iv": iv,
                        },
                    )
            if best is None:
                warnings.append(f"{raw_sym}: no valid OTM put with IV for {exp_str}")
                continue
            cand = best[1]
            bid, ask, mid = cand["bid"], cand["ask"], cand["mid"]
            spread_pct = ((ask - bid) / mid * 100.0) if (mid > 0 and ask >= bid and bid > 0) else 999.0
            vrp_pts = (cand["iv"] - rv20) * 100.0
            ann_yield = (mid / cand["strike"]) * (365.0 / dte) * 100.0 if (mid > 0 and cand["strike"] > 0) else 0.0

            fails: list[str] = []
            if cand["oi"] < min_oi:
                fails.append(f"OI {cand['oi']}<{min_oi}")
            if spread_pct > max_spread_pct:
                fails.append(f"spread {spread_pct:.1f}%>{max_spread_pct:g}%")
            if vrp_pts <= 0:
                fails.append(f"VRP {vrp_pts:+.1f}<=0")
            if earn_in_win:
                fails.append("earnings")
            if not term_ok:
                fails.append(f"VIX/3M>{max_vix_3m_ratio:g}")

            rows.append(
                WheelScanRow(
                    symbol=raw_sym,
                    spot=round(spot, 2),
                    expiry=exp_str,
                    dte=dte,
                    strike=round(cand["strike"], 2),
                    collateral_usd=round(cand["strike"] * CONTRACT_MULT, 2),
                    delta=round(cand["delta"], 3),
                    bid=round(bid, 2),
                    ask=round(ask, 2),
                    mid=round(mid, 2),
                    spread_pct=round(spread_pct, 1),
                    oi=cand["oi"],
                    volume=cand["vol"],
                    iv_pct=round(cand["iv"] * 100.0, 1),
                    rv20_pct=round(rv20 * 100.0, 1),
                    vrp_pts=round(vrp_pts, 1),
                    ann_yield_pct=round(ann_yield, 1),
                    earnings_in_window=earn_in_win,
                    passed=not fails,
                    fail_reasons=tuple(fails),
                )
            )
        except Exception as err:
            warnings.append(f"{raw_sym}: {err}")

    rows.sort(key=lambda r: (not r.passed, -(r.vrp_pts + r.ann_yield_pct * 0.25), r.symbol))
    return rows, warnings


# --- Live Read-Only Alpaca L3 Quote & Shadow Ledger -----------------------------------------


@dataclass(frozen=True)
class LiveWheelQuote:
    plan: WheelPutPlan
    occ_symbol: str
    bid: float | None
    ask: float | None
    mid: float | None
    spread_pct: float | None
    model_minus_mid: float | None


def fetch_live_wheel_quote(
    trading_client: Any,
    option_data_client: Any,
    symbol: str,
    *,
    target_put_delta: float = DEFAULT_PUT_DELTA,
    min_dte: int = DEFAULT_MIN_DTE,
    max_dte: int = DEFAULT_MAX_DTE,
    expiry: dt.date | None = None,
    min_price: float = DEFAULT_MIN_PRICE,
    max_price: float = DEFAULT_MAX_PRICE,
    earnings_dates: set[dt.date] | None = None,
) -> LiveWheelQuote:
    """Fetch read-only Alpaca L3 put quote vs BS model for a wheel CSP candidate."""
    import yfinance as yf
    from alpaca.data.requests import OptionLatestQuoteRequest
    from alpaca.trading.enums import AssetStatus, ContractType
    from alpaca.trading.requests import GetOptionContractsRequest

    sym = symbol.upper().strip()
    tk = yf.Ticker(sym)
    hist = tk.history(period="3mo", auto_adjust=True)
    if hist is None or hist.empty or len(hist) < 22:
        raise WheelError(f"insufficient price history for {sym}")
    closes = hist["Close"].dropna().to_list()
    spot = float(closes[-1])
    rv20 = realized_vol(closes, window=20)

    today = dt.date.today()
    exp = expiry or next_monthly_expiry(today, min_dte=min_dte, max_dte=max_dte)
    dte = max(1, (exp - today).days)

    resp = trading_client.get_option_contracts(
        GetOptionContractsRequest(
            underlying_symbols=[sym],
            status=AssetStatus.ACTIVE,
            expiration_date=exp,
            type=ContractType.PUT,
            strike_price_gte=str(round(spot * 0.65, 2)),
            strike_price_lte=str(round(spot * 1.05, 2)),
            limit=500,
        )
    )
    contracts = getattr(resp, "option_contracts", None) or []
    if not contracts:
        raise WheelError(f"no active {sym} put contracts found for {exp}")
    puts_by_k = {float(c.strike_price): str(c.symbol) for c in contracts}

    # Estimate ATM IV from VIX fallback or Yahoo chain median
    iv = 0.25
    try:
        chain_puts = tk.option_chain(exp.isoformat()).puts
        near = chain_puts[(chain_puts["strike"] >= spot * 0.90) & (chain_puts["strike"] <= spot * 1.05)]
        ivs = [x for x in near["impliedVolatility"].dropna().to_list() if x > 0.01]
        if ivs:
            iv = float(np.median(ivs))
    except Exception:
        pass

    vix_3m_ratio: float | None = None
    term_shape = ""
    try:
        from trader.market_feeds import fetch_vix_term_structure

        vt = fetch_vix_term_structure()
        vix_3m_ratio = vt.ratio_vix_3m
        term_shape = vt.shape
    except Exception:
        pass

    earn_in_win = _has_earnings_in_window(earnings_dates, today, exp)
    p = plan_wheel_put(
        sym,
        exp.isoformat(),
        spot,
        iv,
        rv20,
        dte,
        sorted(puts_by_k),
        target_put_delta=target_put_delta,
        min_price=min_price,
        max_price=max_price,
        vix_3m_ratio=vix_3m_ratio,
        term_shape=term_shape,
        earnings_in_window=earn_in_win,
    )
    occ = puts_by_k[p.strike]
    raw_q = option_data_client.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=[occ]))
    q = raw_q.get(occ)
    bid = ask = mid = spread_pct = gap = None
    if q is not None:
        b = _safe_float(getattr(q, "bid_price", 0.0))
        a = _safe_float(getattr(q, "ask_price", 0.0))
        if b > 0 or a > 0:
            bid = round(b, 3)
            ask = round(a, 3)
            mid = round((b + a) / 2.0, 3) if (b > 0 and a > 0) else round(max(b, a), 3)
            if mid > 0 and b > 0 and a >= b:
                spread_pct = round((a - b) / mid * 100.0, 1)
            gap = round(p.model_credit - mid, 3)

    return LiveWheelQuote(
        plan=p,
        occ_symbol=occ,
        bid=bid,
        ask=ask,
        mid=mid,
        spread_pct=spread_pct,
        model_minus_mid=gap,
    )


class WheelLedger:
    """Append-only JSONL ledger comparing BS model credit vs live Alpaca quote for wheel CSPs."""

    def __init__(self, path: Path = WHEEL_LEDGER_PATH) -> None:
        self.path = path

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out: list[dict[str, Any]] = []
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def append(self, quote: LiveWheelQuote, *, mode: str = "shadow") -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "mode": mode,
            "plan": asdict(quote.plan),
            "occ_symbol": quote.occ_symbol,
            "bid": quote.bid,
            "ask": quote.ask,
            "mid": quote.mid,
            "spread_pct": quote.spread_pct,
            "model_minus_mid": quote.model_minus_mid,
        }
        with self.path.open("a") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
        return entry


# --- Renderers ------------------------------------------------------------------------------


def render_wheel_backtest(r: WheelBacktestResult) -> str:
    return "\n".join([
        f"Modeled Wheel Backtest: {r.symbol} ({r.start} -> {r.end}, 1 ct collateral ${r.collateral_usd:,.0f})",
        f"  Wheel: {r.wheel_return_pct:+.1f}% ({r.wheel_ann_pct:+.1f}%/yr) | Sharpe {r.wheel_sharpe:.2f} | Max DD {r.wheel_max_dd_pct:.1f}% | Net ${r.net_pnl_usd:+,.0f}",
        f"  B&H:   {r.bh_return_pct:+.1f}% ({r.bh_ann_pct:+.1f}%/yr) | Sharpe {r.bh_sharpe:.2f} | Max DD {r.bh_max_dd_pct:.1f}%",
        f"  Cycles: {r.csp_cycles} CSP / {r.cc_cycles} CC | Assign {r.assignments} / Called {r.called_away} | TP {r.early_tp_closes} | Win {r.win_rate_pct:.1f}%",
        f"  Skips: vol={r.skipped_vol} earnings={r.skipped_earnings} | Premium collected: ${r.total_premium_usd:,.0f}",
        "  Yearly P&L: " + ", ".join(f"{yr}: ${pnl:+,.0f}" for yr, pnl in sorted(r.yearly_pnl_usd.items())),
        "  Note: Black-Scholes modeled prices; verify real OPRA spreads via `trader wheel scan` & `trader wheel plan --log-shadow`.",
    ])


def render_wheel_backtest_table(results: Sequence[WheelBacktestResult]) -> str:
    if not results:
        return "No wheel backtest results."
    lines = [
        f"{'Sym':<6} {'Collat':>7} {'W_Ret%':>7} {'W_SR':>5} {'W_DD%':>7} {'BH_Ret%':>8} {'BH_SR':>6} {'BH_DD%':>7} {'CSP/CC':>7} {'Asgn':>4} {'Win%':>6}",
        "-" * 83,
    ]
    for r in results:
        lines.append(
            f"{r.symbol:<6} ${r.collateral_usd:>6,.0f} {r.wheel_return_pct:>+6.1f}% {r.wheel_sharpe:>5.2f} {r.wheel_max_dd_pct:>6.1f}% "
            f"{r.bh_return_pct:>+7.1f}% {r.bh_sharpe:>6.2f} {r.bh_max_dd_pct:>6.1f}% {r.csp_cycles:>3}/{r.cc_cycles:<3} {r.assignments:>4} {r.win_rate_pct:>5.1f}%"
        )
    return "\n".join(lines)


def render_wheel_scan(rows: Sequence[WheelScanRow], warnings: Sequence[str] = ()) -> str:
    lines: list[str] = []
    if not rows:
        lines.append("No matching wheel candidates found.")
    else:
        lines.append(f"Live Wheel CSP Scan ({len(rows)} candidates)")
        lines.append(
            f"{'Sym':<6} {'Spot':>6} {'Exp':<10} {'Strike':>6} {'D':>5} {'Mid':>5} {'Sprd%':>6} {'OI':>5} {'IV%':>5} {'RV%':>5} {'VRP':>5} {'Yld%':>5}  {'Gate'}"
        )
        lines.append("-" * 98)
        for r in rows:
            gate = "PASS" if r.passed else "skip: " + ", ".join(r.fail_reasons)
            sprd = f"{r.spread_pct:.1f}%" if r.spread_pct < 900 else "n/a"
            lines.append(
                f"{r.symbol:<6} {r.spot:>6.2f} {r.expiry:<10} {r.strike:>6.2f} {r.delta:>5.2f} {r.mid:>5.2f} "
                f"{sprd:>6} {r.oi:>5} {r.iv_pct:>5.1f} {r.rv20_pct:>5.1f} {r.vrp_pts:>+5.1f} {r.ann_yield_pct:>5.1f}  {gate}"
            )
    if warnings:
        lines.append("\nWarnings:")
        lines.extend(f"  - {w}" for w in warnings[:10])
    return "\n".join(lines)


def render_live_wheel_quote(q: LiveWheelQuote) -> str:
    p = q.plan
    rv_txt = f"{p.rv_20d * 100:.1f}%" if p.rv_20d is not None else "n/a"
    gate = "PASS" if not p.skip_reasons else "SKIP (" + "; ".join(p.skip_reasons) + ")"
    lines = [
        f"Wheel CSP Plan: {p.symbol} {p.expiry} {p.strike:g}P ({p.dte} DTE, collateral ${p.collateral_usd:,.0f})",
        f"  Spot ${p.spot:.2f} | IV {p.iv * 100:.1f}% | 20d RV {rv_txt} | Delta {p.put_delta:.3f} | Gate: {gate}",
        f"  BS model credit: ${p.model_credit:.2f} ({p.ann_yield_pct:.1f}% ann) | 50% TP: ${p.take_profit_debit:.2f}",
    ]
    if q.mid is not None:
        sprd = f"{q.spread_pct:.1f}%" if q.spread_pct is not None else "n/a"
        gap = f"${q.model_minus_mid:+.2f}" if q.model_minus_mid is not None else "n/a"
        lines.append(
            f"  Alpaca {q.occ_symbol}: bid ${q.bid:.2f} / ask ${q.ask:.2f} / mid ${q.mid:.2f} (spread {sprd}) | model - mid: {gap}"
        )
    else:
        lines.append(f"  Alpaca {q.occ_symbol}: quote unavailable (market closed or empty)")
    return "\n".join(lines)


def render_wheel_ledger(records: Sequence[dict[str, Any]]) -> str:
    if not records:
        return "Wheel ledger empty. Run `trader wheel plan <SYM> --log-shadow` to record model vs live Alpaca mid."
    lines = [
        f"Wheel Model vs Broker Mid Ledger ({len(records)} entries)",
        f"{'Time (UTC)':<20} {'Sym':<6} {'Exp':<10} {'Strike':>6} {'Model':>7} {'Mid':>7} {'Sprd%':>7} {'M-Mid':>7}",
    ]
    for r in records:
        p = r.get("plan", {})
        m = r.get("model_credit")
        mid = r.get("mid")
        sp = r.get("spread_pct")
        gap = r.get("model_minus_mid")
        lines.append(
            f"{str(r.get('ts',''))[:19].replace('T',' '):<20} {str(p.get('symbol','?')):<6} {str(p.get('expiry','?')):<10} "
            f"{p.get('strike',0):>6.2f} "
            f"{f'${m:.2f}' if m is not None else '-':>7} "
            f"{f'${mid:.2f}' if mid is not None else '-':>7} "
            f"{f'{sp:.1f}%' if sp is not None else '-':>7} "
            f"{f'${gap:+.2f}' if gap is not None else '-':>7}"
        )
    return "\n".join(lines)
