"""Weekly QQQ iron condor options sleeve: BS/smile pricer, RV vs VXN vol filter, backtest & Alpaca L3 quotes.

Adapted from Kailua's credit-spread-trader:
  - Rules: sell weekly 20-delta put spread + 10-delta call spread ($10 wide) expiring next Friday;
    50% credit take-profit buyback; skip the week when 20-day realized vol > VXN (implied vol).
  - Empirical safeguard: logs model credit vs live Alpaca mid vs fill credit in `registry/options_ledger.jsonl`
    so you can verify whether Black-Scholes pricing matches actual market quotes before trusting it live.
  - Paper-safe by default: `plan` is read-only; no order is submitted without explicit owner approval
    and passing the hash-locked rails + paper account guard.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from trader.strategies._calendar import is_trading_day

OPTIONS_LEDGER_PATH = Path("registry/options_ledger.jsonl")
DEFAULT_RATE = 0.04
CONTRACT_MULT = 100
_N_CDF = NormalDist().cdf


class CondorError(ValueError):
    pass


# --- Black-Scholes + volatility smile math --------------------------------------------------


def _d1_st(spot: float, strike: float, t: float, vol: float, rate: float) -> tuple[float, float]:
    st = vol * math.sqrt(t)
    return (math.log(spot / strike) + (rate + 0.5 * vol * vol) * t) / st, st


def put_price(spot: float, strike: float, t: float, vol: float, rate: float = DEFAULT_RATE) -> float:
    if t <= 0 or vol <= 0:
        return max(strike - spot, 0.0)
    d1, st = _d1_st(spot, strike, t, vol, rate)
    return strike * math.exp(-rate * t) * _N_CDF(-(d1 - st)) - spot * _N_CDF(-d1)


def call_price(spot: float, strike: float, t: float, vol: float, rate: float = DEFAULT_RATE) -> float:
    if t <= 0 or vol <= 0:
        return max(spot - strike, 0.0)
    return put_price(spot, strike, t, vol, rate) + spot - strike * math.exp(-rate * t)


def put_delta(spot: float, strike: float, t: float, vol: float, rate: float = DEFAULT_RATE) -> float:
    if t <= 0 or vol <= 0:
        return -1.0 if spot < strike else 0.0
    return _N_CDF(_d1_st(spot, strike, t, vol, rate)[0]) - 1.0


def call_delta(spot: float, strike: float, t: float, vol: float, rate: float = DEFAULT_RATE) -> float:
    if t <= 0 or vol <= 0:
        return 1.0 if spot > strike else 0.0
    return _N_CDF(_d1_st(spot, strike, t, vol, rate)[0])


def smile_vol(
    atm_vol: float,
    spot: float,
    strike: float,
    *,
    put_skew: float = 1.0,
    call_skew: float = 0.5,
    floor: float = 0.6,
) -> float:
    """Skew-adjusted IV: puts +put_skew vol pts per 1% OTM, calls -call_skew pts per 1% OTM."""
    pct = (strike - spot) / spot * 100.0
    if pct <= 0:
        return atm_vol - put_skew * pct / 100.0
    return max(atm_vol - call_skew * pct / 100.0, atm_vol * floor)


def realized_vol(closes: Sequence[float], window: int = 20) -> float | None:
    if len(closes) < window + 1:
        return None
    tail = [float(x) for x in closes[-(window + 1) :]]
    if any(x <= 0 for x in tail):
        return None
    rets = [math.log(tail[i] / tail[i - 1]) for i in range(1, len(tail))]
    mean = sum(rets) / window
    return math.sqrt(sum((r - mean) ** 2 for r in rets) / (window - 1) * 252.0)


def vol_filter_ok(
    rv_20d: float | None,
    vxn: float,
    *,
    vix_3m_ratio: float | None = None,
    max_vix_3m_ratio: float = 1.0,
) -> bool:
    """Trade only when implied vol (VXN) >= 20-day realized vol and VIX/VIX3M <= max_vix_3m_ratio."""
    if rv_20d is None or vxn <= 0:
        return False
    if rv_20d > vxn:
        return False
    if vix_3m_ratio is not None and vix_3m_ratio > max_vix_3m_ratio:
        return False
    return True


def next_weekly_friday(today: dt.date, min_dte: int = 4) -> dt.date:
    """Find the upcoming weekly expiration with at least `min_dte` calendar days.

    Weeklies expire on Friday, or on the previous trading day when Friday is a market holiday.
    """
    friday = today + dt.timedelta(days=(4 - today.weekday()) % 7)
    while True:
        cand = friday
        while not is_trading_day(pd.Timestamp(cand)):
            cand -= dt.timedelta(days=1)
        if (cand - today).days >= min_dte:
            return cand
        friday += dt.timedelta(days=7)


# --- Planning & sizing ----------------------------------------------------------------------


@dataclass(frozen=True)
class CondorPlan:
    symbol: str
    expiry: str
    dte: int
    spot: float
    vxn: float
    rv_20d: float | None
    vol_ok: bool
    lp: float
    sp: float
    sc: float
    lc: float
    put_delta: float
    call_delta: float
    put_credit: float
    call_credit: float
    model_credit: float
    max_loss_usd: float
    take_profit_debit: float
    vix_3m_ratio: float | None = None
    term_shape: str = ""
    skew_25d_pts: float | None = None
    rv_forecast: float | None = None

    @property
    def width(self) -> float:
        return max(self.sp - self.lp, self.lc - self.sc)

    def describe(self) -> str:
        return f"{self.symbol} {self.expiry} {self.lp:g}/{self.sp:g}P + {self.sc:g}/{self.lc:g}C"


def plan_condor(
    symbol: str,
    expiry: str,
    spot: float,
    vxn: float,
    rv_20d: float | None,
    dte_days: int,
    strikes: Sequence[float],
    *,
    width: float = 10.0,
    target_put_delta: float = 0.20,
    target_call_delta: float = 0.10,
    take_profit_frac: float = 0.50,
    put_skew: float = 1.0,
    call_skew: float = 0.5,
    vix_3m_ratio: float | None = None,
    max_vix_3m_ratio: float = 1.0,
    term_shape: str = "",
    skew_25d_pts: float | None = None,
    rv_forecast: float | None = None,
    vol_margin: float = 0.0,
) -> CondorPlan:
    if spot <= 0 or vxn <= 0 or dte_days <= 0:
        raise CondorError(f"spot, vxn, dte_days must be positive; got {spot}, {vxn}, {dte_days}")
    uniq = sorted({float(k) for k in strikes})
    puts = [k for k in uniq if k < spot]
    calls = [k for k in uniq if k > spot]
    if not puts or not calls:
        raise CondorError("available strikes do not straddle spot")

    t = dte_days / 365.0
    vol = lambda k: smile_vol(vxn, spot, k, put_skew=put_skew, call_skew=call_skew)
    pd_abs = lambda k: abs(put_delta(spot, k, t, vol(k)))
    cd_abs = lambda k: call_delta(spot, k, t, vol(k))

    sp = min(puts, key=lambda k: (abs(pd_abs(k) - target_put_delta), -k))
    sc = min(calls, key=lambda k: (abs(cd_abs(k) - target_call_delta), k))
    lp_cands = [k for k in uniq if k <= sp - width + 1e-9]
    lc_cands = [k for k in uniq if k >= sc + width - 1e-9]
    if not lp_cands or not lc_cands:
        raise CondorError(f"no wing strikes {width:g} beyond short strikes {sp:g}/{sc:g}")
    lp, lc = max(lp_cands), min(lc_cands)

    pc = put_price(spot, sp, t, vol(sp)) - put_price(spot, lp, t, vol(lp))
    cc = call_price(spot, sc, t, vol(sc)) - call_price(spot, lc, t, vol(lc))
    credit = max(0.0, pc + cc)
    w = max(sp - lp, lc - sc)
    max_loss = max(0.0, (w - credit) * CONTRACT_MULT)
    tp_debit = round(credit * (1.0 - take_profit_frac), 2)

    rv_metric = rv_forecast if rv_forecast is not None else rv_20d
    effective_iv = vxn - vol_margin
    return CondorPlan(
        symbol=symbol.upper(),
        expiry=expiry,
        dte=dte_days,
        spot=round(spot, 2),
        vxn=round(vxn, 4),
        rv_20d=round(rv_20d, 4) if rv_20d is not None else None,
        vol_ok=vol_filter_ok(rv_metric, effective_iv, vix_3m_ratio=vix_3m_ratio, max_vix_3m_ratio=max_vix_3m_ratio),
        lp=lp,
        sp=sp,
        sc=sc,
        lc=lc,
        put_delta=round(pd_abs(sp), 3),
        call_delta=round(cd_abs(sc), 3),
        put_credit=round(pc, 3),
        call_credit=round(cc, 3),
        model_credit=round(credit, 3),
        max_loss_usd=round(max_loss, 2),
        take_profit_debit=tp_debit,
        vix_3m_ratio=round(vix_3m_ratio, 4) if vix_3m_ratio is not None else None,
        term_shape=term_shape,
        skew_25d_pts=round(skew_25d_pts, 2) if skew_25d_pts is not None else None,
        rv_forecast=round(rv_forecast, 4) if rv_forecast is not None else None,
    )


def size_contracts(
    equity_usd: float,
    plan: CondorPlan,
    credit: float | None = None,
    *,
    max_risk_pct: float = 9.0,
    min_contract_cap_pct: float = 12.0,
) -> int:
    c = plan.model_credit if credit is None else credit
    ml = (plan.width - c) * CONTRACT_MULT
    if ml <= 0 or equity_usd <= 0:
        return 0
    n = int((equity_usd * max_risk_pct / 100.0) // ml)
    if n == 0 and ml <= equity_usd * min_contract_cap_pct / 100.0:
        return 1
    return n


# --- Modeled weekly backtest ----------------------------------------------------------------


@dataclass(frozen=True)
class CondorBacktestResult:
    start: str
    end: str
    sleeve_usd: float
    total_pnl_usd: float
    return_pct: float
    annualized_pct: float
    sharpe: float
    max_drawdown_usd: float
    weeks_traded: int
    weeks_skipped: int
    win_rate_pct: float
    avg_credit: float
    yearly_pnl_usd: dict[int, float]


def backtest_weekly_condor(
    closes: pd.Series,
    vxn: pd.Series,
    *,
    symbol: str = "QQQ",
    sleeve_usd: float = 10_000.0,
    width: float = 10.0,
    target_put_delta: float = 0.20,
    target_call_delta: float = 0.10,
    take_profit_frac: float = 0.50,
    put_skew: float = 1.0,
    call_skew: float = 0.5,
    slip_per_leg: float = 0.02,
    commission_per_leg: float = 0.65,
    vix_3m_ratio: pd.Series | None = None,
    max_vix_3m_ratio: float = 1.0,
    vol_filter_mode: str = "rv20",
    vix_term_df: pd.DataFrame | None = None,
    vol_margin: float = 0.0,
) -> CondorBacktestResult:
    """Modeled Black-Scholes weekly iron condor backtest (Fri close entry, 50% TP, vol filter)."""
    if vol_filter_mode not in ("rv20", "har", "har_full", "always"):
        raise CondorError(f"unknown vol_filter_mode {vol_filter_mode!r}; choose rv20, har, har_full, always")
    df = pd.DataFrame({"close": closes, "vxn": vxn / 100.0}).dropna().sort_index()
    if len(df) < 40:
        raise CondorError(f"need at least 40 aligned daily bars, got {len(df)}")

    ratio_vals: np.ndarray | None = None
    if vix_3m_ratio is not None:
        aligned_ratio = vix_3m_ratio.reindex(df.index).ffill()
        ratio_vals = aligned_ratio.to_numpy(dtype=float)

    rv_fc_vals: np.ndarray | None = None
    if vol_filter_mode in ("har", "har_full"):
        from trader.vol_model import HAR_COLS, available_full_cols, build_vol_features, walk_forward_vol_forecast

        feats = build_vol_features(df["close"], iv30=df["vxn"], vix_term=vix_term_df)
        cols = HAR_COLS if vol_filter_mode == "har" else available_full_cols(feats)
        fc = walk_forward_vol_forecast(feats, feature_cols=cols)
        rv_fc_vals = fc.to_numpy(dtype=float)

    dates = df.index
    close_vals = df["close"].to_numpy(dtype=float)
    vxn_vals = df["vxn"].to_numpy(dtype=float)

    # Identify Friday (or last trading day of each ISO week) entries
    week_ids = dates.isocalendar().year * 100 + dates.isocalendar().week
    week_ends = [i for i in range(21, len(dates) - 1) if week_ids.iloc[i] != week_ids.iloc[i + 1]]

    weekly_pnls: list[tuple[dt.date, float, float]] = []  # (exit_date, pnl_usd, credit)
    skipped = 0

    for idx_pos, entry_i in enumerate(week_ends[:-1]):
        exit_i = week_ends[idx_pos + 1]
        dte = int((dates[exit_i].date() - dates[entry_i].date()).days)
        if dte < 4 or dte > 10:
            continue
        spot = float(close_vals[entry_i])
        iv = float(vxn_vals[entry_i])
        rv = realized_vol(close_vals[: entry_i + 1], window=20)
        rv_fc: float | None = None
        r_val: float | None = None
        if ratio_vals is not None and not math.isnan(ratio_vals[entry_i]):
            r_val = float(ratio_vals[entry_i])
        if vol_filter_mode == "always":
            if r_val is not None and r_val > max_vix_3m_ratio:
                skipped += 1
                continue
        else:
            if rv_fc_vals is not None:
                cand_fc = float(rv_fc_vals[entry_i])
                if math.isnan(cand_fc):
                    skipped += 1
                    continue
                rv_fc = cand_fc
            rv_metric = rv_fc if rv_fc is not None else rv
            if not vol_filter_ok(rv_metric, iv - vol_margin, vix_3m_ratio=r_val, max_vix_3m_ratio=max_vix_3m_ratio):
                skipped += 1
                continue
        # Synthetic $1 strike grid around spot (+/- 25%)
        lo = math.floor(spot * 0.75)
        hi = math.ceil(spot * 1.25)
        strikes = [float(k) for k in range(lo, hi + 1)]
        try:
            p = plan_condor(
                symbol, str(dates[exit_i].date()), spot, iv, rv, dte, strikes,
                width=width, target_put_delta=target_put_delta, target_call_delta=target_call_delta,
                take_profit_frac=take_profit_frac, put_skew=put_skew, call_skew=call_skew,
                vix_3m_ratio=r_val, max_vix_3m_ratio=max_vix_3m_ratio,
                rv_forecast=rv_fc, vol_margin=vol_margin,
            )
        except CondorError:
            skipped += 1
            continue

        entry_credit = max(0.0, p.model_credit - 4 * slip_per_leg)
        if entry_credit <= 0.05:
            skipped += 1
            continue
        tp_target = entry_credit * (1.0 - take_profit_frac)
        exit_debit: float | None = None
        exit_date = dates[exit_i].date()

        # Check daily closes mid-week for 50% take-profit hit
        for day_i in range(entry_i + 1, exit_i):
            rem_days = max(1, (dates[exit_i].date() - dates[day_i].date()).days)
            t_rem = rem_days / 365.0
            s_cur = float(close_vals[day_i])
            iv_cur = float(vxn_vals[day_i])
            v_fn = lambda k: smile_vol(iv_cur, s_cur, k, put_skew=put_skew, call_skew=call_skew)
            val = (
                (put_price(s_cur, p.sp, t_rem, v_fn(p.sp)) - put_price(s_cur, p.lp, t_rem, v_fn(p.lp)))
                + (call_price(s_cur, p.sc, t_rem, v_fn(p.sc)) - call_price(s_cur, p.lc, t_rem, v_fn(p.lc)))
            )
            if val <= tp_target:
                exit_debit = val + 4 * slip_per_leg
                exit_date = dates[day_i].date()
                break

        if exit_debit is None:
            # Settlement at expiration
            s_exp = float(close_vals[exit_i])
            put_pay = max(p.sp - s_exp, 0.0) - max(p.lp - s_exp, 0.0)
            call_pay = max(s_exp - p.sc, 0.0) - max(s_exp - p.lc, 0.0)
            exit_debit = put_pay + call_pay

        # 4 legs open (+ 4 legs close if bought back early)
        n_comm_legs = 8 if exit_date < dates[exit_i].date() else 4
        pnl_usd = (entry_credit - exit_debit) * CONTRACT_MULT - n_comm_legs * commission_per_leg
        weekly_pnls.append((exit_date, pnl_usd, entry_credit))

    if not weekly_pnls:
        return CondorBacktestResult(
            str(dates[0].date()), str(dates[-1].date()), sleeve_usd,
            0.0, 0.0, 0.0, 0.0, 0.0, 0, skipped, 0.0, 0.0, {},
        )

    pnls = np.array([x[1] for x in weekly_pnls], dtype=float)
    credits = np.array([x[2] for x in weekly_pnls], dtype=float)
    total_pnl = float(pnls.sum())
    eq = sleeve_usd + np.cumsum(pnls)
    peaks = np.maximum.accumulate(np.insert(eq, 0, sleeve_usd))[1:]
    max_dd = float(np.max(peaks - eq)) if len(eq) else 0.0

    span_yrs = max((dates[-1] - dates[0]).days / 365.25, 0.25)
    ret_pct = 100.0 * total_pnl / sleeve_usd
    ann_pct = ret_pct / span_yrs
    weekly_rets = pnls / sleeve_usd
    sd = float(weekly_rets.std(ddof=1)) if len(weekly_rets) > 1 else 0.0
    sharpe = float(math.sqrt(52.0) * weekly_rets.mean() / sd) if sd > 0 else 0.0
    win_rate = 100.0 * float((pnls > 0).mean())

    yearly: dict[int, float] = {}
    for d, pnl, _ in weekly_pnls:
        yearly[d.year] = round(yearly.get(d.year, 0.0) + pnl, 2)

    return CondorBacktestResult(
        start=str(dates[0].date()),
        end=str(dates[-1].date()),
        sleeve_usd=sleeve_usd,
        total_pnl_usd=round(total_pnl, 2),
        return_pct=round(ret_pct, 2),
        annualized_pct=round(ann_pct, 2),
        sharpe=round(sharpe, 2),
        max_drawdown_usd=round(max_dd, 2),
        weeks_traded=len(weekly_pnls),
        weeks_skipped=skipped,
        win_rate_pct=round(win_rate, 1),
        avg_credit=round(float(credits.mean()), 3),
        yearly_pnl_usd=yearly,
    )


# --- Alpaca Level 3 live quote & MLEG order builder ----------------------------------------


@dataclass(frozen=True)
class LiveCondorQuote:
    plan: CondorPlan
    occ_lp: str
    occ_sp: str
    occ_sc: str
    occ_lc: str
    broker_mid_credit: float | None
    broker_nat_credit: float | None
    model_minus_mid: float | None
    leg_quotes: dict[str, dict[str, float]]
    positioning: dict[str, Any] | None = None


def build_mleg_condor_order(
    occ_lp: str,
    occ_sp: str,
    occ_sc: str,
    occ_lc: str,
    qty: int,
    limit_credit: float,
):
    """Build an Alpaca Level 3 multi-leg iron condor LimitOrderRequest (net credit = negative limit_price)."""
    from alpaca.trading.enums import OrderClass, OrderSide, PositionIntent, TimeInForce
    from alpaca.trading.requests import LimitOrderRequest, OptionLegRequest

    if qty <= 0:
        raise CondorError(f"qty must be positive, got {qty}")
    if limit_credit <= 0:
        raise CondorError(f"limit_credit must be positive, got {limit_credit}")
    return LimitOrderRequest(
        qty=qty,
        order_class=OrderClass.MLEG,
        time_in_force=TimeInForce.DAY,
        limit_price=-round(limit_credit, 2),
        legs=[
            OptionLegRequest(symbol=occ_lp, ratio_qty=1, side=OrderSide.BUY, position_intent=PositionIntent.BUY_TO_OPEN),
            OptionLegRequest(symbol=occ_sp, ratio_qty=1, side=OrderSide.SELL, position_intent=PositionIntent.SELL_TO_OPEN),
            OptionLegRequest(symbol=occ_sc, ratio_qty=1, side=OrderSide.SELL, position_intent=PositionIntent.SELL_TO_OPEN),
            OptionLegRequest(symbol=occ_lc, ratio_qty=1, side=OrderSide.BUY, position_intent=PositionIntent.BUY_TO_OPEN),
        ],
    )


def fetch_live_condor_quote(
    trading_client: Any,
    option_data_client: Any,
    symbol: str = "QQQ",
    *,
    width: float = 10.0,
    target_put_delta: float = 0.20,
    target_call_delta: float = 0.10,
    expiry: dt.date | None = None,
) -> LiveCondorQuote:
    """Fetch live QQQ/VXN vol filter + Alpaca Level 3 option chain & mid quotes vs BS model."""
    import yfinance as yf
    from alpaca.data.requests import OptionLatestQuoteRequest
    from alpaca.trading.enums import AssetStatus
    from alpaca.trading.requests import GetOptionContractsRequest

    sym = symbol.upper()
    vol_ticker = "^VXN" if sym == "QQQ" else "^VIX"
    hist = yf.download([sym, vol_ticker], period="3mo", auto_adjust=True, progress=False)["Close"].dropna()
    if hist.empty or sym not in hist.columns or vol_ticker not in hist.columns:
        raise CondorError(f"failed to fetch recent closes for {sym} and {vol_ticker}")

    spot = float(hist[sym].iloc[-1])
    vxn = float(hist[vol_ticker].iloc[-1]) / 100.0
    rv = realized_vol(hist[sym].to_list(), window=20)

    today = dt.date.today()
    exp = expiry or next_weekly_friday(today, min_dte=4)
    dte = max(1, (exp - today).days)

    resp = trading_client.get_option_contracts(
        GetOptionContractsRequest(
            underlying_symbols=[sym],
            status=AssetStatus.ACTIVE,
            expiration_date=exp,
            strike_price_gte=str(round(spot * 0.80, 2)),
            strike_price_lte=str(round(spot * 1.20, 2)),
            limit=1000,
        )
    )
    contracts = getattr(resp, "option_contracts", None) or []
    if not contracts:
        raise CondorError(f"no active {sym} option contracts found for expiry {exp}")

    puts_by_k: dict[float, str] = {}
    calls_by_k: dict[float, str] = {}
    for c in contracts:
        k = float(c.strike_price)
        ctype = str(getattr(c.type, "value", c.type)).lower()
        if ctype == "put":
            puts_by_k[k] = str(c.symbol)
        elif ctype == "call":
            calls_by_k[k] = str(c.symbol)

    common_strikes = sorted(set(puts_by_k) | set(calls_by_k))

    vix_3m_ratio: float | None = None
    term_shape = ""
    skew_25d_pts: float | None = None
    positioning_dict: dict[str, Any] | None = None
    from trader.market_feeds import fetch_options_positioning, fetch_vix_term_structure

    try:
        vt = fetch_vix_term_structure()
        vix_3m_ratio = vt.ratio_vix_3m
        term_shape = vt.shape
    except Exception:
        pass
    try:
        pos = fetch_options_positioning(sym)
        skew_25d_pts = pos.skew_25d_pts
        positioning_dict = asdict(pos)
    except Exception:
        pass

    p = plan_condor(
        sym, exp.isoformat(), spot, vxn, rv, dte, common_strikes,
        width=width, target_put_delta=target_put_delta, target_call_delta=target_call_delta,
        vix_3m_ratio=vix_3m_ratio, term_shape=term_shape, skew_25d_pts=skew_25d_pts,
    )
    occ_lp = puts_by_k.get(p.lp)
    occ_sp = puts_by_k.get(p.sp)
    occ_sc = calls_by_k.get(p.sc)
    occ_lc = calls_by_k.get(p.lc)
    if not all((occ_lp, occ_sp, occ_sc, occ_lc)):
        raise CondorError(f"missing OCC contract for one or more strikes: {p.describe()}")

    occ_list = [occ_lp, occ_sp, occ_sc, occ_lc]
    raw_quotes = option_data_client.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=occ_list))
    leg_quotes: dict[str, dict[str, float]] = {}
    for occ in occ_list:
        q = raw_quotes.get(occ)
        if q is not None:
            bid = float(getattr(q, "bid_price", 0.0) or 0.0)
            ask = float(getattr(q, "ask_price", 0.0) or 0.0)
            mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else max(bid, ask)
            leg_quotes[occ] = {"bid": round(bid, 3), "ask": round(ask, 3), "mid": round(mid, 3)}

    broker_mid: float | None = None
    broker_nat: float | None = None
    model_gap: float | None = None
    if len(leg_quotes) == 4 and all(v["mid"] > 0 for v in leg_quotes.values()):
        broker_mid = round(
            (leg_quotes[occ_sp]["mid"] - leg_quotes[occ_lp]["mid"])
            + (leg_quotes[occ_sc]["mid"] - leg_quotes[occ_lc]["mid"]),
            3,
        )
        broker_nat = round(
            (leg_quotes[occ_sp]["bid"] - leg_quotes[occ_lp]["ask"])
            + (leg_quotes[occ_sc]["bid"] - leg_quotes[occ_lc]["ask"]),
            3,
        )
        model_gap = round(p.model_credit - broker_mid, 3)

    return LiveCondorQuote(
        plan=p,
        occ_lp=occ_lp,
        occ_sp=occ_sp,
        occ_sc=occ_sc,
        occ_lc=occ_lc,
        broker_mid_credit=broker_mid,
        broker_nat_credit=broker_nat,
        model_minus_mid=model_gap,
        leg_quotes=leg_quotes,
        positioning=positioning_dict,
    )


# --- Model vs Mid vs Fill Ledger ------------------------------------------------------------


class OptionsLedger:
    """Append-only JSONL ledger comparing BS model credit vs live broker mid vs paper fill."""

    def __init__(self, path: Path = OPTIONS_LEDGER_PATH) -> None:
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

    def append(self, quote: LiveCondorQuote, *, mode: str = "shadow", fill_credit: float | None = None) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry: dict[str, Any] = {
            "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "mode": mode,
            "plan": asdict(quote.plan),
            "occ": {"lp": quote.occ_lp, "sp": quote.occ_sp, "sc": quote.occ_sc, "lc": quote.occ_lc},
            "model_credit": quote.plan.model_credit,
            "broker_mid_credit": quote.broker_mid_credit,
            "broker_nat_credit": quote.broker_nat_credit,
            "model_minus_mid": quote.model_minus_mid,
            "fill_credit": fill_credit,
        }
        if quote.positioning is not None:
            entry["positioning"] = quote.positioning
        with self.path.open("a") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
        return entry


def render_live_quote(q: LiveCondorQuote) -> str:
    p = q.plan
    rv_txt = f"{p.rv_20d * 100:.1f}%" if p.rv_20d is not None else "n/a"
    if p.vol_ok:
        vol_status = "PASS (RV <= IV)"
    elif p.rv_20d is not None and p.rv_20d <= p.vxn:
        vol_status = "SKIP (backwardation)"
    elif p.vix_3m_ratio is not None and p.vix_3m_ratio > 1.0:
        vol_status = "SKIP (RV > IV & backwardation)"
    else:
        vol_status = "SKIP (RV > IV)"
    term_txt = f" | VIX/3M {p.vix_3m_ratio:.3f} ({p.term_shape})" if p.vix_3m_ratio is not None else ""
    lines = [
        f"Weekly Iron Condor Plan: {p.describe()} ({p.dte} DTE)",
        f"  Spot ${p.spot:.2f} | IV {p.vxn * 100:.1f}% | 20d RV {rv_txt} | Vol filter: {vol_status}{term_txt}",
        f"  Deltas: short put {p.put_delta:.3f} ({p.sp:g}P) | short call {p.call_delta:.3f} ({p.sc:g}C)",
        f"  BS model credit: ${p.model_credit:.2f} (put ${p.put_credit:.2f} + call ${p.call_credit:.2f}) | 50% TP buyback: ${p.take_profit_debit:.2f} | max loss: ${p.max_loss_usd:.0f}/ct",
    ]
    if q.positioning:
        pos = q.positioning
        skew_pts = pos.get("skew_25d_pts")
        pc_oi = pos.get("pc_oi")
        skew_str = (
            f"25d skew {skew_pts:+.1f} pts (25dP {pos.get('put25_iv_pct'):.1f}% vs 25dC {pos.get('call25_iv_pct'):.1f}%)"
            if skew_pts is not None and pos.get("put25_iv_pct") is not None and pos.get("call25_iv_pct") is not None
            else "25d skew n/a"
        )
        ps = pos.get("implied_put_skew_per_pct")
        cs = pos.get("implied_call_skew_per_pct")
        slope_str = (
            f" | live smile {ps:.2f}/{cs:.2f} vs model 1.00/0.50"
            if ps is not None and cs is not None
            else ""
        )
        pc_str = f" | P/C OI {pc_oi:.2f}" if pc_oi is not None else ""
        lines.append(f"  Options Positioning: {skew_str}{slope_str}{pc_str}")
        pins = pos.get("top_oi_strikes") or []
        if pins:
            pin_txt = ", ".join(f"{s['strike']:g} ({s['total_oi']:,})" for s in pins[:3])
            lines.append(f"  Top OI pins: {pin_txt}")
    if q.broker_mid_credit is not None:
        pct = (q.model_minus_mid / q.broker_mid_credit * 100.0) if q.broker_mid_credit > 0 else 0.0
        lines.append(
            f"  Alpaca live mid: ${q.broker_mid_credit:.2f} (nat ${q.broker_nat_credit:.2f}) | "
            f"model - mid: ${q.model_minus_mid:+.2f} ({pct:+.1f}%)"
        )
    else:
        lines.append("  Alpaca live mid: unavailable (market closed or empty quotes)")
    for label, occ in (("LP", q.occ_lp), ("SP", q.occ_sp), ("SC", q.occ_sc), ("LC", q.occ_lc)):
        lq = q.leg_quotes.get(occ)
        qtxt = f"bid {lq['bid']:.2f} / ask {lq['ask']:.2f} / mid {lq['mid']:.2f}" if lq else "no quote"
        lines.append(f"    {label} {occ}: {qtxt}")
    return "\n".join(lines)


def render_backtest(r: CondorBacktestResult) -> str:
    lines = [
        f"Modeled Weekly Iron Condor Backtest ({r.start} -> {r.end}, sleeve ${r.sleeve_usd:,.0f})",
        f"  Total P&L: ${r.total_pnl_usd:+,.2f} ({r.return_pct:+.1f}%, ~{r.annualized_pct:+.1f}%/yr) | Sharpe {r.sharpe:.2f} | Max DD ${r.max_drawdown_usd:,.2f}",
        f"  Weeks traded: {r.weeks_traded} (skipped {r.weeks_skipped} by RV>IV filter) | Win rate: {r.win_rate_pct:.1f}% | Avg credit: ${r.avg_credit:.2f}",
        "  Yearly P&L: " + ", ".join(f"{yr}: ${pnl:+,.0f}" for yr, pnl in sorted(r.yearly_pnl_usd.items())),
        "  Note: Black-Scholes modeled prices (not historical OPRA quotes); verify against live mid via `trader condor plan --log-shadow`.",
    ]
    return "\n".join(lines)


def render_ledger(records: Sequence[dict[str, Any]]) -> str:
    if not records:
        return "Options ledger empty. Run `trader condor plan --log-shadow` to record model vs live Alpaca mid."
    lines = [
        f"Options Model vs Broker Mid vs Fill Ledger ({len(records)} entries)",
        f"{'Time (UTC)':<20} {'Mode':<7} {'Condor':<32} {'VolOK':<6} {'Model':>7} {'Mid':>7} {'Fill':>7} {'M-Mid':>7}",
    ]
    gaps: list[float] = []
    for r in records:
        p = r.get("plan", {})
        desc = f"{p.get('symbol','?')} {p.get('expiry','?')} {p.get('lp')}/{p.get('sp')}P+{p.get('sc')}/{p.get('lc')}C"
        m = r.get("model_credit")
        mid = r.get("broker_mid_credit")
        fill = r.get("fill_credit")
        gap = r.get("model_minus_mid")
        if gap is not None:
            gaps.append(float(gap))
        lines.append(
            f"{str(r.get('ts',''))[:19].replace('T',' '):<20} {str(r.get('mode','')):<7} {desc:<32} "
            f"{'YES' if p.get('vol_ok') else 'SKIP':<6} "
            f"{f'${m:.2f}' if m is not None else '-':>7} "
            f"{f'${mid:.2f}' if mid is not None else '-':>7} "
            f"{f'${fill:.2f}' if fill is not None else '-':>7} "
            f"{f'${gap:+.2f}' if gap is not None else '-':>7}"
        )
    if gaps:
        arr = np.asarray(gaps, dtype=float)
        lines.append(f"\nModel - Mid gap (n={len(arr)}): mean ${arr.mean():+.3f}  median ${np.median(arr):+.3f}")
    return "\n".join(lines)
