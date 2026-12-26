"""Zero-key official market data feeds & parsers (Cboe VIX term, options skew, CFTC, EDGAR Form 4/13F, FINRA).

Adapted from Carm1ne6/quant-strategies bots for trading-agent using stdlib XML/math
(no lxml or scipy required) and cached disk fetches under data/cache/feeds/.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
import requests

CACHE_DIR = Path("data/cache/feeds")
VIX_TERM_HISTORY_FILE = Path(__file__).resolve().parents[2] / "data" / "vix_term_history.csv"
CFTC_TFF_HISTORY_FILE = Path(__file__).resolve().parents[2] / "data" / "cftc_tff_history.csv"
DEFAULT_SEC_UA = "trading-agent (contact@example.com)"

CBOE_INDEX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{name}_History.csv"
CBOE_INDEXES = ("VIX9D", "VIX", "VIX3M", "VIX6M", "VVIX")

CFTC_TFF_URL = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
CFTC_MARKETS: dict[str, str] = {
    "E-mini S&P 500": "13874A",
    "Nasdaq-100 (E-mini)": "209742",
    "10Y Treasury note": "043602",
    "2Y Treasury note": "042601",
    "Euro FX": "099741",
    "Japanese yen": "097741",
    "VIX futures": "1170E1",
    "CME Bitcoin": "133741",
}
CFTC_SYMBOL_MAP: dict[str, str] = {
    **{s: "E-mini S&P 500" for s in ("SPY", "IVV", "VOO", "SH", "SSO", "UPRO", "DIA")},
    **{s: "Nasdaq-100 (E-mini)" for s in ("QQQ", "PSQ", "TQQQ", "SQQQ", "XLK", "SMH")},
    **{s: "10Y Treasury note" for s in ("TLT", "IEF", "GOVT", "TBF", "TMF", "AGG", "BND")},
    **{s: "2Y Treasury note" for s in ("SHY", "IEI")},
    **{s: "Euro FX" for s in ("FXE", "EFA")},
    **{s: "Japanese yen" for s in ("FXY", "EWJ")},
    **{s: "VIX futures" for s in ("VXX", "UVXY", "SVXY")},
    **{s: "CME Bitcoin" for s in ("IBIT", "FBTC", "BITO", "MSTR", "COIN")},
}

EDGAR_DAILY_INDEX_BASE = "https://www.sec.gov/Archives/edgar/daily-index"
FINRA_SHVOL_URL = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{day}.txt"

# Verified SEC EDGAR CIKs and registered names for 13F-HR consensus tracking.
FUNDS_13F: dict[str, tuple[int, str]] = {
    "Citadel Advisors": (1423053, "CITADEL ADVISORS"),
    "Bridgewater": (1350694, "BRIDGEWATER ASSOCIATES"),
    "Renaissance": (1037389, "RENAISSANCE TECHNOLOGIES"),
    "Two Sigma": (1179392, "TWO SIGMA INVESTMENTS"),
    "D. E. Shaw": (1009207, "D. E. SHAW"),
    "Millennium": (1273087, "MILLENNIUM MANAGEMENT"),
    "AQR": (1167557, "AQR CAPITAL MANAGEMENT"),
    "Point72": (1603466, "POINT72 ASSET MANAGEMENT"),
    "Jane Street": (1595888, "JANE STREET GROUP"),
    "Elliott": (1791786, "ELLIOTT INVESTMENT MANAGEMENT"),
    "Man Group": (1637460, "MAN GROUP"),
}
DOLLAR_RULE_DATE = "2023-01-03"  # filings on/after report whole dollars; earlier in thousands

_SESSION: requests.Session | None = None
_SEC_PACE_LOCK = threading.Lock()
_SEC_LAST_REQ = 0.0
_N_CDF = NormalDist().cdf


class FeedError(ValueError):
    pass


# --- Shared HTTP cache & SEC rate pacer -----------------------------------------------------


def _get_session() -> requests.Session:
    global _SESSION
    if _SESSION is None:
        _SESSION = requests.Session()
    return _SESSION


def _sec_pace(min_gap: float = 0.12) -> None:
    """Thread-safe pacing to stay comfortably under SEC EDGAR's 10 req/s limit."""
    global _SEC_LAST_REQ
    with _SEC_PACE_LOCK:
        wait = _SEC_LAST_REQ + min_gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _SEC_LAST_REQ = time.monotonic()


def cached_get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    retries: int = 3,
    ttl_hours: float = 6.0,
    binary: bool = False,
    user_agent: str | None = None,
    sleep: float = 0.0,
    cache_dir: Path = CACHE_DIR,
) -> str | bytes:
    """GET with disk TTL cache, immediate 404/non-SEC-403 propagation, and retry backoff."""
    key_raw = url + json.dumps(params, sort_keys=True, default=str)
    key = hashlib.sha1(key_raw.encode("utf-8")).hexdigest()[:20]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / key
    if ttl_hours > 0 and cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < ttl_hours * 3600.0:
        raw = cache_file.read_bytes()
        return raw if binary else raw.decode("utf-8", "replace")

    req_headers = dict(headers or {})
    req_headers.setdefault("User-Agent", user_agent or os.getenv("SEC_USER_AGENT", DEFAULT_SEC_UA))
    sess = _get_session()
    last_err: Exception | None = None
    attempts = max(1, int(retries))

    for attempt in range(attempts):
        try:
            if sleep > 0:
                time.sleep(sleep)
            resp = sess.get(url, params=params, headers=req_headers, timeout=timeout)
            if resp.status_code == 200:
                cache_file.write_bytes(resp.content)
                return resp.content if binary else resp.content.decode("utf-8", "replace")
            if resp.status_code == 404 or (resp.status_code == 403 and "sec.gov" not in url.lower()):
                raise FileNotFoundError(f"{resp.status_code} {url}")
            last_err = RuntimeError(f"HTTP {resp.status_code} {url}")
        except FileNotFoundError:
            raise
        except Exception as exc:
            last_err = exc
        if attempt + 1 < attempts:
            time.sleep(1.5 * (attempt + 1))

    raise FeedError(f"GET failed after {attempts} tries: {url}: {last_err}")


def cached_json(url: str, **kwargs: Any) -> Any:
    raw = cached_get(url, **kwargs)
    return json.loads(raw if isinstance(raw, str) else raw.decode("utf-8", "replace"))


def _money_fmt(v: float) -> str:
    a = abs(v)
    sign = "-" if v < 0 else ""
    if a >= 1e9:
        return f"{sign}${a / 1e9:,.2f}B"
    if a >= 1e6:
        return f"{sign}${a / 1e6:,.1f}M"
    if a >= 1e3:
        return f"{sign}${a / 1e3:,.0f}K"
    return f"{sign}${a:,.0f}"


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if math.isnan(f) else f


def _pct_rank(series: pd.Series, value: float) -> float:
    clean = series.dropna()
    return float((clean <= value).mean() * 100.0) if not clean.empty else float("nan")


# --- Feed 1: Cboe VIX Term Structure --------------------------------------------------------


@dataclass(frozen=True)
class VixTermSnapshot:
    as_of: str
    vix9d: float | None
    vix: float
    vix3m: float
    vix6m: float | None
    vvix: float | None
    ratio_9d_vix: float | None
    ratio_vix_3m: float
    ratio_3m_6m: float | None
    pctile_vix_3y: float
    pctile_vix_3m_3y: float
    pctile_vvix_3y: float | None
    shape: str  # "backwardation" | "full_contango" | "mixed"
    backwardation: bool


def parse_cboe_index_csv(raw_csv: str, name: str) -> pd.Series:
    """Parse a Cboe historical index CSV into a sorted float Series indexed by date."""
    df = pd.read_csv(io.StringIO(raw_csv))
    if df.empty or df.shape[1] < 2:
        raise FeedError(f"Cboe CSV for {name} is empty or malformed")
    df.columns = [str(c).strip() for c in df.columns]
    date_col = "DATE" if "DATE" in df.columns else df.columns[0]
    dates = pd.to_datetime(df[date_col], format="%m/%d/%Y", errors="coerce")
    if dates.isna().all():
        dates = pd.to_datetime(df[date_col], errors="coerce")
    val_col = "CLOSE" if "CLOSE" in df.columns else (name if name in df.columns else df.columns[-1])
    vals = pd.to_numeric(df[val_col], errors="coerce")
    ser = pd.Series(vals.to_numpy(), index=dates, name=name).dropna()
    ser = ser[~ser.index.isna()]
    return ser[~ser.index.duplicated(keep="last")].sort_index()


def compute_vix_term_structure(series_map: dict[str, pd.Series], *, years: int = 3) -> VixTermSnapshot:
    """Compute Cboe VIX term-structure ratios, curve shape, and trailing percentiles."""
    vix_s = series_map.get("VIX")
    vix3m_s = series_map.get("VIX3M")
    if vix_s is None or vix3m_s is None or vix_s.empty or vix3m_s.empty:
        raise FeedError("VIX and VIX3M series are required to compute term structure")

    core = pd.concat([vix_s.rename("VIX"), vix3m_s.rename("VIX3M")], axis=1).dropna().sort_index()
    if core.empty:
        raise FeedError("no aligned VIX and VIX3M observations")

    df = core.copy()
    for col in ("VIX9D", "VIX6M", "VVIX"):
        opt = series_map.get(col)
        df[col] = opt.reindex(core.index) if opt is not None else np.nan

    last_idx = df.index[-1]
    hist = df[df.index > last_idx - pd.DateOffset(years=years)]
    if hist.empty:
        hist = df

    last = df.iloc[-1]
    vix = float(last["VIX"])
    vix3m = float(last["VIX3M"])
    if vix3m <= 0:
        raise FeedError(f"invalid non-positive VIX3M value {vix3m}")

    vix9d = _opt_float(last["VIX9D"])
    vix6m = _opt_float(last["VIX6M"])
    vvix = _opt_float(last["VVIX"])

    ratio_9d_vix = round(vix9d / vix, 4) if (vix9d is not None and vix > 0) else None
    ratio_vix_3m = round(vix / vix3m, 4)
    ratio_3m_6m = round(vix3m / vix6m, 4) if (vix6m is not None and vix6m > 0) else None
    backwardation = vix > vix3m

    if backwardation:
        shape = "backwardation"
    elif vix9d is not None and vix6m is not None and vix9d <= vix <= vix3m <= vix6m:
        shape = "full_contango"
    else:
        shape = "mixed"

    hist_ratio = (hist["VIX"] / hist["VIX3M"]).dropna()
    hist_vvix = hist["VVIX"].dropna()
    pct_vvix = round(_pct_rank(hist_vvix, vvix), 1) if (vvix is not None and not hist_vvix.empty) else None

    return VixTermSnapshot(
        as_of=str(pd.Timestamp(last_idx).date()),
        vix9d=round(vix9d, 2) if vix9d is not None else None,
        vix=round(vix, 2),
        vix3m=round(vix3m, 2),
        vix6m=round(vix6m, 2) if vix6m is not None else None,
        vvix=round(vvix, 2) if vvix is not None else None,
        ratio_9d_vix=ratio_9d_vix,
        ratio_vix_3m=ratio_vix_3m,
        ratio_3m_6m=ratio_3m_6m,
        pctile_vix_3y=round(_pct_rank(hist["VIX"], vix), 1),
        pctile_vix_3m_3y=round(_pct_rank(hist_ratio, vix / vix3m), 1),
        pctile_vvix_3y=pct_vvix,
        shape=shape,
        backwardation=backwardation,
    )


def fetch_vix_term_history(
    indexes: Sequence[str] = CBOE_INDEXES,
    *,
    ttl_hours: float = 3.0,
    cache_dir: Path = CACHE_DIR,
) -> pd.DataFrame:
    """Download Cboe historical daily closes for the requested VIX indexes."""
    series_map: dict[str, pd.Series] = {}
    for name in indexes:
        key = name.upper().strip()
        try:
            raw = cached_get(
                CBOE_INDEX_URL.format(name=key),
                ttl_hours=ttl_hours,
                timeout=30.0,
                cache_dir=cache_dir,
            )
            text = raw if isinstance(raw, str) else raw.decode("utf-8", "replace")
            series_map[key] = parse_cboe_index_csv(text, key)
        except Exception as exc:
            if key in ("VIX", "VIX3M"):
                raise FeedError(f"failed to fetch required Cboe series {key}: {exc}") from exc
    if not series_map:
        raise FeedError("no Cboe VIX index series fetched")
    return pd.DataFrame(series_map).sort_index()


def fetch_vix_term_structure(
    *,
    years: int = 3,
    ttl_hours: float = 3.0,
    cache_dir: Path = CACHE_DIR,
) -> VixTermSnapshot:
    df = fetch_vix_term_history(CBOE_INDEXES, ttl_hours=ttl_hours, cache_dir=cache_dir)
    return compute_vix_term_structure({c: df[c].dropna() for c in df.columns}, years=years)


def render_vix_term(snap: VixTermSnapshot) -> str:
    pts = []
    if snap.vix9d is not None:
        pts.append(f"VIX9D {snap.vix9d:.2f}")
    pts.extend([f"VIX {snap.vix:.2f}", f"VIX3M {snap.vix3m:.2f}"])
    if snap.vix6m is not None:
        pts.append(f"VIX6M {snap.vix6m:.2f}")
    if snap.vvix is not None:
        pts.append(f"VVIX {snap.vvix:.2f}")

    lines = [
        f"Cboe Volatility Term Structure (as of {snap.as_of})",
        "  " + " | ".join(pts),
        f"  Shape: {snap.shape} ({'BACKWARDATION' if snap.backwardation else 'contango'})"
        f" | VIX/VIX3M={snap.ratio_vix_3m:.3f} ({snap.pctile_vix_3m_3y:.0f}th pctile 3y)"
        f" | VIX {snap.pctile_vix_3y:.0f}th pctile 3y",
    ]
    extras = []
    if snap.ratio_9d_vix is not None:
        extras.append(f"9D/VIX={snap.ratio_9d_vix:.3f}")
    if snap.ratio_3m_6m is not None:
        extras.append(f"3M/6M={snap.ratio_3m_6m:.3f}")
    if snap.pctile_vvix_3y is not None:
        extras.append(f"VVIX {snap.pctile_vvix_3y:.0f}th pctile")
    if extras:
        lines.append("  " + " | ".join(extras))
    return "\n".join(lines)


# --- Feed 2: Options 25-Delta Skew & Open Interest Pins -------------------------------------


@dataclass(frozen=True)
class OptionsPositioning:
    symbol: str
    spot: float
    expiries: int
    nearest_exp: str
    pc_oi: float
    pc_vol: float
    pc_oi_nearest: float
    call_oi: int
    put_oi: int
    call_vol: int
    put_vol: int
    skew_expiry: str | None
    skew_days: int | None
    atm_iv_pct: float | None
    put25_strike: float | None
    put25_iv_pct: float | None
    call25_strike: float | None
    call25_iv_pct: float | None
    skew_25d_pts: float | None
    implied_put_skew_per_pct: float | None
    implied_call_skew_per_pct: float | None
    top_oi_strikes: tuple[dict[str, Any], ...]


def bs_option_delta(kind: str, spot: float, strike: float, t_years: float, iv: float, rate: float = 0.0) -> float:
    """Black-Scholes delta using stdlib NormalDist (no scipy)."""
    if t_years <= 0 or iv <= 0 or spot <= 0 or strike <= 0:
        return float("nan")
    d1 = (math.log(spot / strike) + (rate + 0.5 * iv * iv) * t_years) / (iv * math.sqrt(t_years))
    cdf = _N_CDF(d1)
    return cdf if kind == "call" else cdf - 1.0


def analyze_options_positioning(symbol: str, spot: float, chain_df: pd.DataFrame) -> OptionsPositioning:
    """Compute P/C ratios, 30d 25-delta skew, implied smile slopes, and top OI strikes."""
    if spot <= 0 or chain_df.empty:
        raise FeedError(f"cannot analyze options positioning for {symbol}: empty chain or non-positive spot")

    df = chain_df.copy()
    df[["volume", "openInterest"]] = df[["volume", "openInterest"]].fillna(0.0)
    calls = df[df["kind"] == "call"]
    puts = df[df["kind"] == "put"]

    call_oi = int(calls["openInterest"].sum())
    put_oi = int(puts["openInterest"].sum())
    call_vol = int(calls["volume"].sum())
    put_vol = int(puts["volume"].sum())
    pc_oi = round(put_oi / max(call_oi, 1), 3)
    pc_vol = round(put_vol / max(call_vol, 1), 3)

    near = df[df["days"] == df["days"].min()]
    nearest_exp = str(near["expiry"].iloc[0])
    near_put_oi = float(near[near["kind"] == "put"]["openInterest"].sum())
    near_call_oi = float(near[near["kind"] == "call"]["openInterest"].sum())
    pc_oi_nearest = round(near_put_oi / max(near_call_oi, 1.0), 3)

    skew_expiry: str | None = None
    skew_days: int | None = None
    atm_iv_pct: float | None = None
    put25_strike: float | None = None
    put25_iv_pct: float | None = None
    call25_strike: float | None = None
    call25_iv_pct: float | None = None
    skew_25d_pts: float | None = None
    implied_put_skew: float | None = None
    implied_call_skew: float | None = None

    cand = df[df["days"] >= 7]
    if not cand.empty:
        best_idx = (cand["days"] - 30).abs().idxmin()
        skew_expiry = str(cand.loc[best_idx, "expiry"])
        x = cand[cand["expiry"] == skew_expiry].copy()
        skew_days = int(x["days"].iloc[0])
        t_years = skew_days / 365.0
        x = x[(x["impliedVolatility"] > 0.02) & (x["impliedVolatility"] < 3.0) & (x["bid"] > 0)].copy()
        if not x.empty and t_years > 0:
            x["delta"] = [
                bs_option_delta(k, spot, float(s), t_years, float(v))
                for k, s, v in zip(x["kind"], x["strike"], x["impliedVolatility"])
            ]
            pu = x[(x["kind"] == "put") & (x["strike"] < spot)].dropna(subset=["delta"])
            ca = x[(x["kind"] == "call") & (x["strike"] > spot)].dropna(subset=["delta"])
            atm_pool = x[x["kind"] == "call"]
            if atm_pool.empty:
                atm_pool = x
            if not pu.empty and not ca.empty and not atm_pool.empty:
                p25 = pu.iloc[(pu["delta"] + 0.25).abs().argsort()].iloc[0]
                c25 = ca.iloc[(ca["delta"] - 0.25).abs().argsort()].iloc[0]
                atm = atm_pool.iloc[(atm_pool["strike"] - spot).abs().argsort()].iloc[0]

                atm_iv = float(atm["impliedVolatility"])
                p25_iv = float(p25["impliedVolatility"])
                c25_iv = float(c25["impliedVolatility"])
                p25_k = float(p25["strike"])
                c25_k = float(c25["strike"])

                atm_iv_pct = round(atm_iv * 100.0, 2)
                put25_strike = p25_k
                put25_iv_pct = round(p25_iv * 100.0, 2)
                call25_strike = c25_k
                call25_iv_pct = round(c25_iv * 100.0, 2)
                skew_25d_pts = round((p25_iv - c25_iv) * 100.0, 2)

                put_otm_pct = (spot - p25_k) / spot * 100.0
                if put_otm_pct > 0.2:
                    implied_put_skew = round(((p25_iv - atm_iv) * 100.0) / put_otm_pct, 3)
                call_otm_pct = (c25_k - spot) / spot * 100.0
                if call_otm_pct > 0.2:
                    implied_call_skew = round(((atm_iv - c25_iv) * 100.0) / call_otm_pct, 3)

    strikes = df.groupby(["strike", "kind"])["openInterest"].sum().unstack().fillna(0.0)
    for col in ("call", "put"):
        if col not in strikes.columns:
            strikes[col] = 0.0
    strikes = strikes.rename(columns={"call": "call_oi", "put": "put_oi"})
    strikes["total_oi"] = strikes["call_oi"] + strikes["put_oi"]
    near_spot = (
        strikes[(strikes.index > spot * 0.85) & (strikes.index < spot * 1.15)]
        .sort_values("total_oi", ascending=False)
        .head(6)
    )
    top_oi = tuple(
        {
            "strike": float(k),
            "call_oi": int(row["call_oi"]),
            "put_oi": int(row["put_oi"]),
            "total_oi": int(row["total_oi"]),
        }
        for k, row in near_spot.iterrows()
    )

    return OptionsPositioning(
        symbol=symbol.upper(),
        spot=round(float(spot), 2),
        expiries=int(df["expiry"].nunique()),
        nearest_exp=nearest_exp,
        pc_oi=pc_oi,
        pc_vol=pc_vol,
        pc_oi_nearest=pc_oi_nearest,
        call_oi=call_oi,
        put_oi=put_oi,
        call_vol=call_vol,
        put_vol=put_vol,
        skew_expiry=skew_expiry,
        skew_days=skew_days,
        atm_iv_pct=atm_iv_pct,
        put25_strike=put25_strike,
        put25_iv_pct=put25_iv_pct,
        call25_strike=call25_strike,
        call25_iv_pct=call25_iv_pct,
        skew_25d_pts=skew_25d_pts,
        implied_put_skew_per_pct=implied_put_skew,
        implied_call_skew_per_pct=implied_call_skew,
        top_oi_strikes=top_oi,
    )


def fetch_options_positioning(
    symbol: str,
    *,
    max_days: int = 45,
    max_expiries: int = 6,
) -> OptionsPositioning:
    """Fetch Yahoo Finance option chains for `symbol` and compute skew & OI positioning."""
    import yfinance as yf

    sym = symbol.upper().strip()
    tk = yf.Ticker(sym)
    hist = tk.history(period="5d")
    if hist.empty:
        raise FeedError(f"{sym}: no recent price data from Yahoo Finance")
    spot = float(hist["Close"].iloc[-1])
    today = dt.date.today()

    def _dte(exp: str) -> int:
        return (dt.date.fromisoformat(exp) - today).days

    all_exps = [e for e in tk.options if 0 <= _dte(e) <= max_days]
    exps = list(all_exps[:max_expiries])
    far = [e for e in all_exps if _dte(e) >= 7]
    for target in (30, 45):
        if far:
            exps.append(min(far, key=lambda e: abs(_dte(e) - target)))
    exps = sorted(set(exps))
    if not exps:
        raise FeedError(f"{sym}: no option expiries within {max_days} days")

    frames: list[pd.DataFrame] = []
    for exp in exps:
        chain = None
        last_err: Exception | None = None
        for _ in range(3):
            try:
                chain = tk.option_chain(exp)
                break
            except Exception as exc:
                last_err = exc
                time.sleep(1.0)
        if chain is None:
            continue
        days = _dte(exp)
        for kind, df_side in (("call", chain.calls), ("put", chain.puts)):
            sub = df_side[["strike", "volume", "openInterest", "impliedVolatility", "bid", "ask"]].copy()
            sub["kind"] = kind
            sub["expiry"] = exp
            sub["days"] = days
            frames.append(sub)

    if not frames:
        raise FeedError(f"{sym}: failed to load option chains ({last_err})")
    return analyze_options_positioning(sym, spot, pd.concat(frames, ignore_index=True))


def render_options_positioning(items: Sequence[OptionsPositioning]) -> str:
    if not items:
        return "No options positioning data."
    lines = ["Options Positioning & 25-Delta Skew"]
    for p in items:
        lines.append(
            f"  {p.symbol} (${p.spot:,.2f}, {p.expiries} exps) | "
            f"P/C OI {p.pc_oi:.2f} (nearest {p.nearest_exp}: {p.pc_oi_nearest:.2f}) | P/C Vol {p.pc_vol:.2f}"
        )
        if p.skew_25d_pts is not None:
            slope_txt = ""
            if p.implied_put_skew_per_pct is not None or p.implied_call_skew_per_pct is not None:
                ps = f"{p.implied_put_skew_per_pct:.2f}" if p.implied_put_skew_per_pct is not None else "-"
                cs = f"{p.implied_call_skew_per_pct:.2f}" if p.implied_call_skew_per_pct is not None else "-"
                slope_txt = f" | slope(put/call per 1% OTM): {ps} / {cs}"
            lines.append(
                f"    30d Skew ({p.skew_expiry}, {p.skew_days}d): ATM {p.atm_iv_pct:.1f}% | "
                f"25dP {p.put25_strike:g} ({p.put25_iv_pct:.1f}%) vs 25dC {p.call25_strike:g} ({p.call25_iv_pct:.1f}%) -> "
                f"{p.skew_25d_pts:+.1f} pts{slope_txt}"
            )
        if p.top_oi_strikes:
            pins = ", ".join(
                f"{s['strike']:g} ({s['total_oi']:,}: C {s['call_oi']:,} / P {s['put_oi']:,})"
                for s in p.top_oi_strikes[:4]
            )
            lines.append(f"    Top OI pins (±15%): {pins}")
    return "\n".join(lines)


# --- Feed 3: CFTC TFF Leveraged Funds Positioning -------------------------------------------


@dataclass(frozen=True)
class CftcPositioning:
    market: str
    report_date: str
    long: int
    short: int
    net: int
    net_wk_chg: int
    net_pct_oi: float
    pctile_3y: float
    weeks: int
    extreme: str  # "LONG_CROWDED" | "SHORT_CROWDED" | ""


def parse_cftc_tff_rows(market_label: str, rows: Sequence[dict[str, Any]]) -> CftcPositioning | None:
    """Parse CFTC Socrata TFF rows for one contract into a positioning summary."""
    if not rows:
        return None
    df = pd.DataFrame(rows)
    required = {"report_date_as_yyyy_mm_dd", "lev_money_positions_long", "lev_money_positions_short", "open_interest_all"}
    if not required <= set(df.columns):
        return None
    df["date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"], errors="coerce")
    for col in ("lev_money_positions_long", "lev_money_positions_short", "open_interest_all"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "lev_money_positions_long", "lev_money_positions_short", "open_interest_all"])
    if df.empty:
        return None
    df = df.sort_values("date").reset_index(drop=True)
    df["net"] = df["lev_money_positions_long"] - df["lev_money_positions_short"]

    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else last
    oi = float(last["open_interest_all"])
    net_val = int(last["net"])
    pctile = _pct_rank(df["net"], float(last["net"]))
    extreme = "LONG_CROWDED" if pctile >= 90.0 else ("SHORT_CROWDED" if pctile <= 10.0 else "")

    return CftcPositioning(
        market=market_label,
        report_date=str(pd.Timestamp(last["date"]).date()),
        long=int(last["lev_money_positions_long"]),
        short=int(last["lev_money_positions_short"]),
        net=net_val,
        net_wk_chg=int(last["net"] - prev["net"]) if len(df) >= 2 else 0,
        net_pct_oi=round((net_val / oi * 100.0) if oi > 0 else 0.0, 2),
        pctile_3y=round(pctile, 1),
        weeks=len(df),
        extreme=extreme,
    )


def fetch_cftc_positioning(
    markets: Sequence[str] | None = None,
    *,
    years: int = 3,
    ttl_hours: float = 6.0,
    cache_dir: Path = CACHE_DIR,
) -> list[CftcPositioning]:
    """Fetch CFTC Traders in Financial Futures (TFF) Leveraged Funds net positioning."""
    labels = list(CFTC_MARKETS) if markets is None else [m.strip() for m in markets if m.strip()]
    unknown = [m for m in labels if m not in CFTC_MARKETS]
    if unknown:
        raise FeedError(f"unknown CFTC market(s): {', '.join(unknown)}")

    since = (dt.date.today() - dt.timedelta(days=365 * years + 14)).isoformat()
    out: list[CftcPositioning] = []
    for label in labels:
        code = CFTC_MARKETS[label]
        rows = cached_json(
            CFTC_TFF_URL,
            params={
                "$where": f"cftc_contract_market_code='{code}' AND report_date_as_yyyy_mm_dd >= '{since}'",
                "$order": "report_date_as_yyyy_mm_dd DESC",
                "$limit": 400,
                "$select": "market_and_exchange_names,report_date_as_yyyy_mm_dd,lev_money_positions_long,lev_money_positions_short,open_interest_all",
            },
            ttl_hours=ttl_hours,
            cache_dir=cache_dir,
        )
        parsed = parse_cftc_tff_rows(label, rows)
        if parsed is not None:
            out.append(parsed)
    return out


def render_cftc_positioning(items: Sequence[CftcPositioning]) -> str:
    if not items:
        return "No CFTC TFF positioning rows."
    latest = max(i.report_date for i in items)
    lines = [
        f"CFTC TFF Leveraged Funds Positioning (report {latest})",
        f"{'Market':<22} {'Net':>10} {'WkChg':>9} {'%OI':>7} {'3yPct':>6}  Flag",
    ]
    for i in items:
        lines.append(
            f"{i.market:<22} {i.net:>+10,} {i.net_wk_chg:>+9,} {i.net_pct_oi:>+6.1f}% {i.pctile_3y:>5.0f}%  {i.extreme}"
        )
    return "\n".join(lines)


# --- Feed 4: SEC EDGAR Form 4 Open-Market Insider Cluster Buys ------------------------------


@dataclass(frozen=True)
class Form4Buy:
    date: str
    ticker: str
    company: str
    insider: str
    role: str
    shares: float
    price: float
    dollars: float
    filing_url: str
    filing_date: str = ""
    is_10b5_1: bool = False


@dataclass(frozen=True)
class Form4Cluster:
    ticker: str
    company: str
    latest_date: str
    insiders: int
    buys: int
    total_dollars: float
    who: tuple[str, ...]
    roles: tuple[str, ...]
    filing_url: str


_EDGAR_FORM4_RE = re.compile(r"(edgar/data/\d+/(\d{10}-\d{2}-\d{6})\.txt)")
_FORM4_TOKEN_RE = re.compile(r"(?:^|\s)4\s+\d+\s+\d{4}-\d{2}-\d{2}\s+(edgar/data/\d+/(\d{10}-\d{2}-\d{6})\.txt)")
_OWNERSHIP_DOC_RE = re.compile(r"<ownershipDocument\b[^>]*>.*?</ownershipDocument>", re.S)


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _find_child(el: ET.Element | None, name: str) -> ET.Element | None:
    if el is None:
        return None
    for child in el:
        if _local_tag(child.tag) == name:
            return child
    return None


def _find_text(el: ET.Element | None, path: Sequence[str]) -> str:
    cur = el
    for part in path:
        cur = _find_child(cur, part)
        if cur is None:
            return ""
    return (cur.text or "").strip()


def parse_edgar_company_index_form4(index_text: str) -> list[str]:
    """Extract unique EDGAR Form 4 archive relative paths from an EDGAR daily company.*.idx file."""
    seen: set[str] = set()
    items: list[str] = []
    for ln in index_text.splitlines():
        if len(ln) > 100 and ln[62:74].strip() == "4":
            m = _EDGAR_FORM4_RE.search(ln)
        else:
            m = _FORM4_TOKEN_RE.search(ln)
        if m and m.group(2) not in seen:
            seen.add(m.group(2))
            items.append(m.group(1))
    return items


def parse_form4_xml(filing_text: str, filing_url: str = "", *, filing_date: str = "") -> list[Form4Buy]:
    """Parse an EDGAR Form 4 filing and keep only open-market buys (code P, Acquired)."""
    m = _OWNERSHIP_DOC_RE.search(filing_text)
    if not m:
        return []
    try:
        root = ET.fromstring(m.group(0))
    except ET.ParseError:
        return []

    issuer = _find_child(root, "issuer")
    ticker = _find_text(issuer, ("issuerTradingSymbol",)).upper().strip()
    if not ticker or ticker in {"NONE", "N/A", "NA"}:
        return []
    company = _find_text(issuer, ("issuerName",))
    is_10b5_1 = _find_text(root, ("aff10b5One",)).lower() in ("1", "true")

    owners: list[tuple[str, str]] = []
    for ro in root:
        if _local_tag(ro.tag) != "reportingOwner":
            continue
        rel = _find_child(ro, "reportingOwnerRelationship")
        role = _find_text(rel, ("officerTitle",))
        if not role:
            if _find_text(rel, ("isDirector",)).lower() in ("1", "true"):
                role = "Director"
            elif _find_text(rel, ("isTenPercentOwner",)).lower() in ("1", "true"):
                role = "10% owner"
            else:
                role = "Other"
        name = _find_text(ro, ("reportingOwnerId", "rptOwnerName"))
        owners.append((name, role[:28]))
    if not owners:
        return []

    rows: list[Form4Buy] = []
    for tr in root.iter():
        if _local_tag(tr.tag) != "nonDerivativeTransaction":
            continue
        code = _find_text(tr, ("transactionCoding", "transactionCode")).upper()
        acq_disp = _find_text(tr, ("transactionAmounts", "transactionAcquiredDisposedCode", "value")).upper()
        if code != "P" or acq_disp != "A":
            continue
        try:
            shares = float(_find_text(tr, ("transactionAmounts", "transactionShares", "value")))
            price = float(_find_text(tr, ("transactionAmounts", "transactionPricePerShare", "value")) or "0")
        except ValueError:
            continue
        if shares <= 0 or price <= 0:
            continue
        rows.append(
            Form4Buy(
                date=_find_text(tr, ("transactionDate", "value"))[:10],
                ticker=ticker,
                company=company,
                insider=owners[0][0],
                role=owners[0][1],
                shares=shares,
                price=price,
                dollars=shares * price,
                filing_url=filing_url,
                filing_date=filing_date,
                is_10b5_1=is_10b5_1,
            )
        )
    return rows


def aggregate_form4_clusters(
    buys: Sequence[Form4Buy],
    *,
    min_dollars: float = 25_000.0,
    min_cluster_insiders: int = 2,
    big_single_dollars: float = 250_000.0,
    symbols: Sequence[str] | None = None,
) -> list[Form4Cluster]:
    """Group open-market Form 4 buys by ticker, retaining clusters, big buys, or watchlist matches."""
    sym_filter = {s.upper().strip() for s in symbols if s.strip()} if symbols else None
    filtered = [b for b in buys if b.ticker and b.dollars >= min_dollars]
    grouped: dict[str, list[Form4Buy]] = {}
    for b in filtered:
        grouped.setdefault(b.ticker, []).append(b)

    clusters: list[Form4Cluster] = []
    for ticker, grp in grouped.items():
        grp_sorted = sorted(grp, key=lambda x: (x.dollars, x.date), reverse=True)
        unique_who = tuple(dict.fromkeys(b.insider for b in grp_sorted if b.insider))
        unique_roles = tuple(dict.fromkeys(b.role for b in grp_sorted if b.role))
        insiders_cnt = len(unique_who) if unique_who else len(grp_sorted)
        total_dollars = sum(b.dollars for b in grp_sorted)
        is_match = (
            insiders_cnt >= min_cluster_insiders
            or total_dollars >= big_single_dollars
            or (sym_filter is not None and ticker in sym_filter)
        )
        if not is_match:
            continue
        clusters.append(
            Form4Cluster(
                ticker=ticker,
                company=grp_sorted[0].company,
                latest_date=max(b.date for b in grp_sorted),
                insiders=insiders_cnt,
                buys=len(grp_sorted),
                total_dollars=total_dollars,
                who=unique_who[:3],
                roles=unique_roles[:3],
                filing_url=grp_sorted[0].filing_url,
            )
        )
    clusters.sort(key=lambda c: (c.insiders >= min_cluster_insiders, c.insiders, c.total_dollars), reverse=True)
    return clusters


def _edgar_form4_index_days(days: int, *, cache_dir: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    today = dt.date.today()
    q = (today.month - 1) // 3 + 1
    year = today.year
    for _ in range(3):
        try:
            _sec_pace()
            idx = cached_json(f"{EDGAR_DAILY_INDEX_BASE}/{year}/QTR{q}/index.json", ttl_hours=1.0, cache_dir=cache_dir)
            names = sorted(
                (i["name"] for i in idx["directory"]["item"] if i["name"].startswith("company.")),
                reverse=True,
            )
            out.extend((nm.split(".")[1], f"{EDGAR_DAILY_INDEX_BASE}/{year}/QTR{q}/{nm}") for nm in names)
        except Exception:
            pass
        if len(out) >= days:
            break
        q -= 1
        if q == 0:
            q, year = 4, year - 1
    return out[:days]


def fetch_form4_insider_buys(
    *,
    days: int = 2,
    max_filings: int = 300,
    min_dollars: float = 25_000.0,
    symbols: Sequence[str] | None = None,
    cache_dir: Path = CACHE_DIR,
) -> tuple[list[Form4Buy], list[Form4Cluster]]:
    """Fetch recent EDGAR Form 4 filings and extract open-market insider purchases & clusters."""
    index_urls = _edgar_form4_index_days(days, cache_dir=cache_dir)
    if not index_urls:
        raise FeedError("no EDGAR daily Form 4 index files found")

    paths: list[str] = []
    for _, url in index_urls:
        _sec_pace()
        raw = cached_get(url, ttl_hours=1.0, cache_dir=cache_dir)
        text = raw if isinstance(raw, str) else raw.decode("utf-8", "replace")
        paths.extend(parse_edgar_company_index_form4(text))
    paths = list(dict.fromkeys(paths))[:max_filings]

    def _fetch_one(rel_path: str) -> list[Form4Buy]:
        url = f"https://www.sec.gov/Archives/{rel_path}"
        try:
            _sec_pace()
            raw = cached_get(url, ttl_hours=24.0 * 30.0, retries=2, cache_dir=cache_dir)
            text = raw if isinstance(raw, str) else raw.decode("utf-8", "replace")
            return parse_form4_xml(text, filing_url=url)
        except Exception:
            return []

    buys: list[Form4Buy] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for parsed in pool.map(_fetch_one, paths):
            buys.extend(parsed)

    buys = [b for b in buys if b.dollars >= min_dollars]
    buys.sort(key=lambda b: b.dollars, reverse=True)
    clusters = aggregate_form4_clusters(buys, min_dollars=min_dollars, symbols=symbols)
    return buys, clusters


def render_form4_report(buys: Sequence[Form4Buy], clusters: Sequence[Form4Cluster], *, top: int = 15) -> str:
    lines = [f"SEC Form 4 Open-Market Insider Buys (code P): {len(buys)} purchases, {len(clusters)} highlights"]
    if clusters:
        lines.append("\nClusters & Significant Buys")
        lines.append(f"{'Ticker':<7} {'Date':<10} {'Ins':>3} {'Buys':>4} {'Total':>10}  Insiders")
        for c in clusters[:top]:
            who = ", ".join(c.who)
            lines.append(f"{c.ticker:<7} {c.latest_date:<10} {c.insiders:>3} {c.buys:>4} {_money_fmt(c.total_dollars):>10}  {who}")
    if buys:
        lines.append("\nLargest Individual Buys")
        lines.append(f"{'Ticker':<7} {'Date':<10} {'Dollars':>10} {'Price':>8}  {'Insider':<22} Role")
        for b in buys[:top]:
            lines.append(
                f"{b.ticker:<7} {b.date:<10} {_money_fmt(b.dollars):>10} ${b.price:>7.2f}  {b.insider[:22]:<22} {b.role}"
            )
    return "\n".join(lines)


# --- Feed 5: FINRA Reg SHO Daily Short Volume -----------------------------------------------


@dataclass(frozen=True)
class ShortVolumeReading:
    date: str
    symbol: str
    short_vol: int
    total_vol: int
    short_ratio_pct: float
    avg_ratio_pct: float | None
    diff_pts: float | None
    zscore: float | None
    vol_vs_avg: float | None


def parse_finra_short_volume_text(raw_text: str) -> pd.DataFrame:
    """Parse FINRA pipe-delimited Reg SHO daily short volume text."""
    df = pd.read_csv(io.StringIO(raw_text), sep="|", dtype={"Date": str})
    if df.empty or "Date" not in df.columns or "Symbol" not in df.columns:
        return pd.DataFrame(columns=["Date", "Symbol", "ShortVolume", "ShortExemptVolume", "TotalVolume"])
    df = df[df["Date"].astype(str).str.len() == 8].copy()
    df["Symbol"] = df["Symbol"].astype(str).str.upper().str.strip()
    for col in ("ShortVolume", "ShortExemptVolume", "TotalVolume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0
    return df


def analyze_short_volume(
    df: pd.DataFrame,
    tickers: Sequence[str],
    *,
    top_market_wide: int = 10,
    min_market_vol: int = 2_000_000,
) -> tuple[list[ShortVolumeReading], list[ShortVolumeReading]]:
    """Compute watchlist short-ratio z-scores vs trailing window and market-wide extremes."""
    if df.empty:
        return [], []
    days = sorted(df["Date"].astype(str).unique())
    last_day = days[-1]
    last_iso = f"{last_day[:4]}-{last_day[4:6]}-{last_day[6:]}"

    watchlist: list[ShortVolumeReading] = []
    for raw_sym in tickers:
        sym = raw_sym.upper().strip()
        if not sym:
            continue
        sub = df[df["Symbol"] == sym]
        today = sub[sub["Date"] == last_day]
        prior = sub[sub["Date"] != last_day]
        if today.empty:
            continue
        tv_now = float(today["TotalVolume"].sum())
        if tv_now <= 0:
            continue
        sv_now = float(today["ShortVolume"].sum())
        ratio_now = sv_now / tv_now * 100.0

        avg_ratio: float | None = None
        diff_pts: float | None = None
        zscore: float | None = None
        vol_vs_avg: float | None = None
        if not prior.empty:
            by_day = prior.groupby("Date")[["ShortVolume", "TotalVolume"]].sum()
            by_day = by_day[by_day["TotalVolume"] > 0]
            if not by_day.empty:
                ratios = by_day["ShortVolume"] / by_day["TotalVolume"] * 100.0
                avg_ratio = float(ratios.mean())
                diff_pts = ratio_now - avg_ratio
                if len(ratios) >= 2:
                    sd = float(ratios.std())
                    if sd > 0 and not math.isnan(sd):
                        zscore = (ratio_now - avg_ratio) / sd
                avg_tv = float(by_day["TotalVolume"].mean())
                if avg_tv > 0:
                    vol_vs_avg = tv_now / avg_tv

        watchlist.append(
            ShortVolumeReading(
                date=last_iso,
                symbol=sym,
                short_vol=int(sv_now),
                total_vol=int(tv_now),
                short_ratio_pct=round(ratio_now, 2),
                avg_ratio_pct=round(avg_ratio, 2) if avg_ratio is not None else None,
                diff_pts=round(diff_pts, 2) if diff_pts is not None else None,
                zscore=round(zscore, 2) if zscore is not None else None,
                vol_vs_avg=round(vol_vs_avg, 2) if vol_vs_avg is not None else None,
            )
        )

    day_agg = df[df["Date"] == last_day].groupby("Symbol", as_index=False)[["ShortVolume", "TotalVolume"]].sum()
    day_agg = day_agg[day_agg["TotalVolume"] >= min_market_vol].copy()
    day_agg["ratio"] = day_agg["ShortVolume"] / day_agg["TotalVolume"] * 100.0
    day_agg = day_agg.sort_values("ratio", ascending=False).head(top_market_wide)
    market_top = [
        ShortVolumeReading(
            date=last_iso,
            symbol=str(row["Symbol"]),
            short_vol=int(row["ShortVolume"]),
            total_vol=int(row["TotalVolume"]),
            short_ratio_pct=round(float(row["ratio"]), 2),
            avg_ratio_pct=None,
            diff_pts=None,
            zscore=None,
            vol_vs_avg=None,
        )
        for _, row in day_agg.iterrows()
    ]
    return watchlist, market_top


def fetch_finra_short_volume(
    tickers: Sequence[str],
    *,
    window: int = 20,
    top_market_wide: int = 10,
    cache_dir: Path = CACHE_DIR,
) -> tuple[list[ShortVolumeReading], list[ShortVolumeReading]]:
    """Fetch `window + 1` recent FINRA Reg SHO files and analyze short-volume ratios."""
    frames: list[pd.DataFrame] = []
    today = dt.date.today()
    cur = today
    tried = 0
    needed = max(2, window + 1)

    while len(frames) < needed and tried < needed * 2 + 14:
        tried += 1
        if cur.weekday() < 5:
            ds = cur.strftime("%Y%m%d")
            ttl = 24.0 * 30.0 if cur < today else 1.0
            try:
                raw = cached_get(
                    FINRA_SHVOL_URL.format(day=ds),
                    ttl_hours=ttl,
                    retries=2,
                    timeout=30.0,
                    cache_dir=cache_dir,
                )
                text = raw if isinstance(raw, str) else raw.decode("utf-8", "replace")
                parsed = parse_finra_short_volume_text(text)
                if not parsed.empty:
                    frames.append(parsed)
            except FileNotFoundError:
                pass
            except Exception:
                pass
        cur -= dt.timedelta(days=1)

    if not frames:
        raise FeedError("no FINRA Reg SHO short-volume files available")
    return analyze_short_volume(pd.concat(frames, ignore_index=True), tickers, top_market_wide=top_market_wide)


def render_short_volume(
    watchlist: Sequence[ShortVolumeReading],
    market_top: Sequence[ShortVolumeReading],
) -> str:
    if not watchlist and not market_top:
        return "No FINRA short-volume readings."
    day = (watchlist[0] if watchlist else market_top[0]).date
    lines = [f"FINRA Reg SHO Daily Short Volume ({day})"]
    if watchlist:
        lines.append(f"{'Ticker':<7} {'ShortRatio':>10} {'AvgRatio':>9} {'Diff':>7} {'ZScore':>7} {'Vol/Avg':>8}  TotalVol")
        for r in watchlist:
            avg_s = f"{r.avg_ratio_pct:.1f}%" if r.avg_ratio_pct is not None else "-"
            diff_s = f"{r.diff_pts:+.1f}" if r.diff_pts is not None else "-"
            z_s = f"{r.zscore:+.1f}" if r.zscore is not None else "-"
            v_s = f"{r.vol_vs_avg:.2f}x" if r.vol_vs_avg is not None else "-"
            lines.append(f"{r.symbol:<7} {r.short_ratio_pct:>9.1f}% {avg_s:>9} {diff_s:>7} {z_s:>7} {v_s:>8}  {r.total_vol:,}")
    if market_top:
        lines.append("\nMarket-wide Highest Short Ratio (>= 2M shares)")
        lines.append(f"{'Ticker':<7} {'ShortRatio':>10} {'ShortVol':>12} {'TotalVol':>12}")
        for r in market_top:
            lines.append(f"{r.symbol:<7} {r.short_ratio_pct:>9.1f}% {r.short_vol:>12,} {r.total_vol:>12,}")
    return "\n".join(lines)


# --- Feed 6: SEC 13F-HR Institutional Consensus ---------------------------------------------


@dataclass(frozen=True)
class Institutional13FReport:
    funds_compared: tuple[tuple[str, str], ...]
    most_added: tuple[dict[str, Any], ...]
    most_cut: tuple[dict[str, Any], ...]
    warnings: tuple[str, ...]


def parse_13f_xml(raw_xml: bytes, *, filed_date: str) -> pd.DataFrame:
    """Parse an SEC 13F-HR XML information table (namespace-agnostic) into CUSIP holdings."""
    mult = 1.0 if filed_date >= DOLLAR_RULE_DATE else 1000.0
    rows: list[tuple[str, str, float, float]] = []

    for _, el in ET.iterparse(io.BytesIO(raw_xml), events=("end",)):
        if _local_tag(el.tag) != "infoTable":
            continue
        data: dict[str, str] = {}
        for child in el.iter():
            data[_local_tag(child.tag)] = (child.text or "").strip()
        el.clear()
        if data.get("putCall"):
            continue
        if data.get("sshPrnamtType", "SH").upper() != "SH":
            continue
        try:
            cusip = data["cusip"].upper()
            name = data["nameOfIssuer"]
            val = float(data["value"]) * mult
            shares = float(data["sshPrnamt"])
        except (KeyError, ValueError):
            continue
        rows.append((cusip, name, val, shares))

    if not rows:
        return pd.DataFrame(columns=["cusip", "name", "value", "shares"])
    df = pd.DataFrame(rows, columns=["cusip", "name", "value", "shares"])
    return df.groupby("cusip", as_index=False).agg(
        name=("name", "first"),
        value=("value", "sum"),
        shares=("shares", "sum"),
    )


def compare_13f_holdings(cur: pd.DataFrame, prev: pd.DataFrame) -> pd.DataFrame:
    """Compare current vs prior quarter 13F-HR holdings per CUSIP."""
    merged = cur.merge(prev, on="cusip", how="outer", suffixes=("", "_p"))
    if merged.empty:
        return pd.DataFrame(columns=["cusip", "name", "value", "shares", "value_p", "shares_p", "trade", "chg_pct", "kind"])
    merged["name"] = merged["name"].fillna(merged["name_p"]).fillna("")
    for col in ("value", "shares", "value_p", "shares_p"):
        merged[col] = merged[col].fillna(0.0)

    px = merged["value"] / merged["shares"].where(merged["shares"] > 0)
    px = px.fillna(merged["value_p"] / merged["shares_p"].where(merged["shares_p"] > 0)).fillna(0.0)
    merged["trade"] = (merged["shares"] - merged["shares_p"]) * px
    merged["chg_pct"] = (merged["shares"] / merged["shares_p"].where(merged["shares_p"] > 0) - 1.0) * 100.0
    merged["kind"] = "hold"
    merged.loc[(merged["shares_p"] == 0) & (merged["shares"] > 0), "kind"] = "NEW"
    merged.loc[(merged["shares"] == 0) & (merged["shares_p"] > 0), "kind"] = "EXIT"
    return merged


def summarize_13f_consensus(
    fund_frames: Sequence[tuple[str, str, pd.DataFrame]],
    *,
    min_trade_usd: float = 1_000_000.0,
    top: int = 15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rank securities most widely added and cut across compared 13F managers."""
    if not fund_frames:
        return [], []
    tagged: list[pd.DataFrame] = []
    for fund, period, df in fund_frames:
        if df.empty:
            continue
        copy = df.copy()
        copy["fund"] = fund
        copy["period"] = period
        tagged.append(copy)
    if not tagged:
        return [], []
    all_df = pd.concat(tagged, ignore_index=True)

    def _agg(mask: pd.Series, ascending_trade: bool) -> list[dict[str, Any]]:
        sub = all_df[mask]
        if sub.empty:
            return []
        grp = sub.groupby("cusip", as_index=False).agg(
            name=("name", "first"),
            funds=("fund", "nunique"),
            traded=("trade", "sum"),
            who=("fund", lambda s: ", ".join(sorted(set(s))[:4])),
        )
        grp = grp.sort_values(["funds", "traded"], ascending=[False, ascending_trade]).head(top)
        return [
            {
                "cusip": str(row["cusip"]),
                "name": str(row["name"]),
                "funds": int(row["funds"]),
                "est_traded": float(row["traded"]),
                "who": str(row["who"]),
            }
            for _, row in grp.iterrows()
        ]

    most_added = _agg(all_df["trade"] > min_trade_usd, ascending_trade=False)
    most_cut = _agg(all_df["trade"] < -min_trade_usd, ascending_trade=True)
    return most_added, most_cut


def _latest_13f_filings(cik: int, expect: str, *, ttl_hours: float, cache_dir: Path) -> list[dict[str, str]]:
    _sec_pace()
    sub = cached_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", ttl_hours=ttl_hours, cache_dir=cache_dir)
    reg_name = str(sub.get("name", ""))
    if expect.upper() not in reg_name.upper():
        raise FeedError(f"CIK {cik} registered as {reg_name!r}, expected {expect!r}")
    rec = sub["filings"]["recent"]
    out: list[dict[str, str]] = []
    for i, form in enumerate(rec["form"]):
        if form != "13F-HR":
            continue
        out.append(
            {
                "acc": str(rec["accessionNumber"][i]),
                "filed": str(rec["filingDate"][i]),
                "period": str(rec["reportDate"][i]),
                "name": reg_name,
            }
        )
        if len(out) == 2:
            break
    return out


def _load_13f_filing_holdings(cik: int, filing: dict[str, str], *, ttl_hours: float, cache_dir: Path) -> pd.DataFrame:
    acc = filing["acc"].replace("-", "")
    _sec_pace()
    idx = cached_json(
        f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/index.json",
        ttl_hours=ttl_hours,
        cache_dir=cache_dir,
    )
    items = idx["directory"]["item"]
    xmls = [i["name"] for i in items if i["name"].lower().endswith(".xml") and "primary_doc" not in i["name"].lower()]
    if not xmls:
        raise FeedError(f"no 13F XML information table in {filing['acc']}")
    sizes = {i["name"]: int(i.get("size") or 0) for i in items}
    xmls.sort(key=lambda name: -sizes.get(name, 0))
    _sec_pace()
    raw = cached_get(
        f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{xmls[0]}",
        binary=True,
        ttl_hours=ttl_hours,
        cache_dir=cache_dir,
    )
    raw_bytes = raw if isinstance(raw, bytes) else raw.encode("utf-8")
    return parse_13f_xml(raw_bytes, filed_date=filing["filed"])


def fetch_13f_consensus(
    funds: Sequence[str] | None = None,
    *,
    top: int = 15,
    ttl_hours: float = 12.0,
    cache_dir: Path = CACHE_DIR,
) -> Institutional13FReport:
    """Download latest two 13F-HR filings per fund and compute consensus adds & cuts."""
    labels = list(FUNDS_13F) if funds is None else [f.strip() for f in funds if f.strip()]
    unknown = [f for f in labels if f not in FUNDS_13F]
    if unknown:
        raise FeedError(f"unknown 13F fund(s): {', '.join(unknown)}")

    warnings: list[str] = []
    compared: list[tuple[str, str]] = []
    fund_frames: list[tuple[str, str, pd.DataFrame]] = []

    for label in labels:
        cik, expect = FUNDS_13F[label]
        try:
            filings = _latest_13f_filings(cik, expect, ttl_hours=ttl_hours, cache_dir=cache_dir)
            if len(filings) < 2:
                warnings.append(f"{label}: fewer than two 13F-HR filings")
                continue
            cur = _load_13f_filing_holdings(cik, filings[0], ttl_hours=ttl_hours, cache_dir=cache_dir)
            prev = _load_13f_filing_holdings(cik, filings[1], ttl_hours=ttl_hours, cache_dir=cache_dir)
            comp = compare_13f_holdings(cur, prev)
            compared.append((label, filings[0]["period"]))
            fund_frames.append((label, filings[0]["period"], comp))
        except Exception as exc:
            warnings.append(f"{label}: {exc}")

    if not fund_frames:
        raise FeedError("no 13F-HR filings could be loaded" + (f" ({'; '.join(warnings[:3])})" if warnings else ""))

    added, cut = summarize_13f_consensus(fund_frames, top=top)
    return Institutional13FReport(
        funds_compared=tuple(compared),
        most_added=tuple(added),
        most_cut=tuple(cut),
        warnings=tuple(warnings),
    )


def render_13f_consensus(report: Institutional13FReport) -> str:
    funds_str = ", ".join(f"{name} ({period})" for name, period in report.funds_compared)
    lines = [f"SEC 13F-HR Institutional Consensus ({len(report.funds_compared)} funds: {funds_str})"]
    for title, rows in (("Most Added (> $1M est.)", report.most_added), ("Most Cut / Exited (> $1M est.)", report.most_cut)):
        lines.append(f"\n{title}")
        if not rows:
            lines.append("  none")
            continue
        lines.append(f"{'Issuer':<30} {'Funds':>5} {'EstTraded':>11}  Managers")
        for r in rows:
            lines.append(f"{str(r['name'])[:29]:<30} {r['funds']:>5} {_money_fmt(r['est_traded']):>11}  {r['who']}")
    if report.warnings:
        lines.append("\nWarnings: " + "; ".join(report.warnings))
    return "\n".join(lines)


# --- Persistent Local History Caches (Strategy Backtesting, Zero Network I/O) ---------------


def refresh_vix_term_history(
    *,
    path: Path = VIX_TERM_HISTORY_FILE,
    ttl_hours: float = 3.0,
    cache_dir: Path = CACHE_DIR,
) -> pd.DataFrame:
    """Download full Cboe VIX term-structure history, compute ratios, and save to CSV."""
    df = fetch_vix_term_history(CBOE_INDEXES, ttl_hours=ttl_hours, cache_dir=cache_dir)
    out = df.copy()
    if "VIX" in out.columns and "VIX3M" in out.columns:
        out["ratio_vix_3m"] = out["VIX"] / out["VIX3M"].replace(0.0, np.nan)
    if "VIX9D" in out.columns and "VIX" in out.columns:
        out["ratio_9d_vix"] = out["VIX9D"] / out["VIX"].replace(0.0, np.nan)
    to_write = out.copy()
    to_write.insert(0, "date", pd.to_datetime(to_write.index).strftime("%Y-%m-%d"))
    path.parent.mkdir(parents=True, exist_ok=True)
    to_write.to_csv(path, index=False)
    load_vix_term_history.cache_clear()
    _vix_align_frame.cache_clear()
    return out


@lru_cache(maxsize=4)
def load_vix_term_history(path: Path = VIX_TERM_HISTORY_FILE) -> pd.DataFrame:
    """Load cached Cboe VIX term-structure history from CSV (empty if missing, never hits network)."""
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty or "date" not in df.columns:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date").sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[~df.index.duplicated(keep="last")]


@lru_cache(maxsize=4)
def _vix_align_frame(path: Path = VIX_TERM_HISTORY_FILE) -> pd.DataFrame:
    """Cached tz-naive VIX table ready for fast pd.merge_asof alignment."""
    df = load_vix_term_history(path)
    if df.empty:
        return pd.DataFrame()
    out = pd.DataFrame({"d": pd.to_datetime(df.index).tz_localize(None).astype("datetime64[ns]")})
    for col in ("VIX", "ratio_vix_3m", "ratio_9d_vix"):
        out[col] = df[col].to_numpy(dtype=float) if col in df.columns else np.nan
    return out.sort_values("d").reset_index(drop=True)


def parse_cftc_tff_history(market_label: str, code: str, rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Parse CFTC Socrata rows into causal weekly history (available_date = report_date + 3 days)."""
    cols = ["market", "code", "report_date", "available_date", "long", "short", "open_interest", "net", "net_pct_oi"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    required = {"report_date_as_yyyy_mm_dd", "lev_money_positions_long", "lev_money_positions_short", "open_interest_all"}
    if not required <= set(df.columns):
        return pd.DataFrame(columns=cols)
    rdate = pd.to_datetime(df["report_date_as_yyyy_mm_dd"], errors="coerce")
    long_v = pd.to_numeric(df["lev_money_positions_long"], errors="coerce")
    short_v = pd.to_numeric(df["lev_money_positions_short"], errors="coerce")
    oi_v = pd.to_numeric(df["open_interest_all"], errors="coerce")
    clean = pd.DataFrame({
        "rdate": rdate,
        "long": long_v,
        "short": short_v,
        "open_interest": oi_v,
    }).dropna()
    if clean.empty:
        return pd.DataFrame(columns=cols)
    clean = clean.sort_values("rdate").drop_duplicates(subset=["rdate"], keep="last").reset_index(drop=True)
    net_v = clean["long"] - clean["short"]
    oi_safe = clean["open_interest"].replace(0.0, np.nan)
    return pd.DataFrame({
        "market": market_label,
        "code": code,
        "report_date": clean["rdate"].dt.strftime("%Y-%m-%d"),
        "available_date": (clean["rdate"] + pd.Timedelta(days=3)).dt.strftime("%Y-%m-%d"),
        "long": clean["long"].astype(int),
        "short": clean["short"].astype(int),
        "open_interest": clean["open_interest"].astype(int),
        "net": net_v.astype(int),
        "net_pct_oi": (net_v / oi_safe * 100.0).fillna(0.0).round(3),
    })


def cftc_causal_percentiles(
    df: pd.DataFrame,
    *,
    window_weeks: int = 156,
    min_weeks: int = 52,
) -> pd.DataFrame:
    """Compute causal trailing percentile rank [0, 100] of `net` using only weeks <= row i."""
    if df.empty:
        out = df.copy()
        out["pctile_3y"] = pd.Series(dtype=float)
        return out
    out = df.sort_values("report_date").reset_index(drop=True).copy()
    nets = pd.to_numeric(out["net"], errors="coerce").to_numpy(dtype=float)
    pctiles = np.full(len(nets), np.nan, dtype=float)
    for i in range(len(nets)):
        if math.isnan(nets[i]):
            continue
        start = max(0, i - window_weeks + 1)
        win = nets[start : i + 1]
        valid = win[~np.isnan(win)]
        if len(valid) >= min_weeks:
            pctiles[i] = round(float((valid <= nets[i]).mean() * 100.0), 2)
    out["pctile_3y"] = pctiles
    return out


def refresh_cftc_history(
    markets: Sequence[str] | None = None,
    *,
    years: int = 15,
    path: Path = CFTC_TFF_HISTORY_FILE,
    ttl_hours: float = 6.0,
    cache_dir: Path = CACHE_DIR,
) -> pd.DataFrame:
    """Download multi-year weekly CFTC TFF history per market, compute causal percentiles, and save CSV."""
    labels = list(CFTC_MARKETS) if markets is None else [m.strip() for m in markets if m.strip()]
    unknown = [m for m in labels if m not in CFTC_MARKETS]
    if unknown:
        raise FeedError(f"unknown CFTC market(s): {', '.join(unknown)}")

    since = (dt.date.today() - dt.timedelta(days=365 * years + 14)).isoformat()
    frames: list[pd.DataFrame] = []
    for label in labels:
        code = CFTC_MARKETS[label]
        rows = cached_json(
            CFTC_TFF_URL,
            params={
                "$where": f"cftc_contract_market_code='{code}' AND report_date_as_yyyy_mm_dd >= '{since}'",
                "$order": "report_date_as_yyyy_mm_dd DESC",
                "$limit": 1000,
                "$select": "market_and_exchange_names,report_date_as_yyyy_mm_dd,lev_money_positions_long,lev_money_positions_short,open_interest_all",
            },
            ttl_hours=ttl_hours,
            cache_dir=cache_dir,
        )
        parsed = parse_cftc_tff_history(label, code, rows)
        if not parsed.empty:
            frames.append(cftc_causal_percentiles(parsed))

    if not frames:
        raise FeedError("downloaded zero valid CFTC TFF history rows")
    out = pd.concat(frames, ignore_index=True).sort_values(["market", "available_date"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    load_cftc_tff_history.cache_clear()
    _cftc_by_market.cache_clear()
    return out


@lru_cache(maxsize=4)
def load_cftc_tff_history(path: Path = CFTC_TFF_HISTORY_FILE) -> pd.DataFrame:
    """Load cached weekly CFTC TFF history from CSV (empty if missing, never hits network)."""
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty or not {"market", "available_date", "net"}.issubset(df.columns):
        return pd.DataFrame()
    for col in ("long", "short", "open_interest", "net", "net_pct_oi", "pctile_3y"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "pctile_3y" not in df.columns or df["pctile_3y"].isna().all():
        parts = [cftc_causal_percentiles(grp) for _, grp in df.groupby("market", sort=False)]
        df = pd.concat(parts, ignore_index=True) if parts else df
    return df.sort_values(["market", "available_date"]).reset_index(drop=True)


@lru_cache(maxsize=4)
def _cftc_by_market(path: Path = CFTC_TFF_HISTORY_FILE) -> dict[str, pd.DataFrame]:
    """Pre-indexed per-market CFTC history with Timestamp `available_date` for fast MCPT lookups."""
    df = load_cftc_tff_history(path)
    if df.empty:
        return {}
    out: dict[str, pd.DataFrame] = {}
    for market, grp in df.groupby("market", sort=False):
        sub = grp[["available_date", "net", "net_pct_oi", "pctile_3y"]].copy()
        sub["available_date"] = pd.to_datetime(sub["available_date"], errors="coerce").astype("datetime64[ns]")
        sub = sub.dropna(subset=["available_date"]).sort_values("available_date").reset_index(drop=True)
        out[str(market)] = sub
    return out


def cftc_series_for_symbol(symbol: str, *, path: Path = CFTC_TFF_HISTORY_FILE) -> pd.DataFrame:
    """Return cached weekly CFTC TFF series (`available_date`, `net`, `net_pct_oi`, `pctile_3y`) for `symbol`."""
    market = CFTC_SYMBOL_MAP.get(symbol.upper().strip())
    if not market:
        return pd.DataFrame(columns=["available_date", "net", "net_pct_oi", "pctile_3y"])
    table = _cftc_by_market(path)
    found = table.get(market)
    return found if found is not None else pd.DataFrame(columns=["available_date", "net", "net_pct_oi", "pctile_3y"])
