"""Macro / credit crash early-warning monitor and long-equity exposure overlay.

Adapted from Kailua's ai_crash_monitor.py (market signals M1-M8, fixed thresholds never tuned):
  M1 High-yield credit spread (FRED BAMLH0A0HYM2)   AMBER +0.75 pts/3mo or >=5.0%; RED +1.50 or >=6.5%
  M2 CCC credit spread (FRED BAMLH0A3HYC)           AMBER +1.5 pts/3mo; RED +3.0
  M3 BBB credit spread (FRED BAMLC0A4CBBB)          AMBER +0.30 pts/3mo; RED +0.60
  M4 AI borrower stocks (CRWV, ORCL, NBIS)          avg drawdown from 1y high: AMBER <=-30%; RED <=-50%
  M5 Semis leadership (SMH/QQQ, NVDA vs 200d SMA)   AMBER one below 200d; RED both below 200d
  M6 Mag 7 breadth (# of Mag 7 above 200d SMA)      AMBER <=4; RED <=2
  M7 Rate shock (FRED DGS10 3mo change, ^MOVE)      AMBER +0.50 pts or MOVE>=120; RED +0.90 or MOVE>=150
  M8 Equity volatility (^VIX)                       AMBER >=25; RED >=35

Warning score = sum(status), where GREEN=0, AMBER=1, RED=2:
  score <= 3  NORMAL    -> 1.0x exposure
  score 4..6  ELEVATED  -> 0.5x exposure cap on new long entries
  score >= 7  HIGH      -> 0.0x (pauses new long entries; exits remain allowed)
"""

from __future__ import annotations

import datetime as dt
import io
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

CRASH_MONITOR_FILE = Path("data/crash_monitor.json")
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
FRED_SERIES = ("BAMLH0A0HYM2", "BAMLH0A3HYC", "BAMLC0A4CBBB", "DGS10")
MACRO_CONTEXT_FRED_SERIES = ("T10Y2Y", "T10Y3M", "NFCI", "SAHMREALTIME")
MAG7 = ("AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA")
AI_BORROWERS = ("CRWV", "ORCL", "NBIS")
MARKET_TICKERS = ("QQQ", "SMH", "^VIX", "^MOVE") + MAG7 + AI_BORROWERS

GREEN, AMBER, RED = 0, 1, 2
STATUS_LABEL = {GREEN: "GREEN", AMBER: "AMBER", RED: "RED"}
DEFAULT_MAX_AGE_DAYS = 4


@dataclass(frozen=True)
class SignalReading:
    id: str
    name: str
    status: str  # GREEN | AMBER | RED
    score: int  # 0 | 1 | 2
    reading: str
    thresholds: str


@dataclass(frozen=True)
class CrashMonitorSnapshot:
    as_of: str  # YYYY-MM-DD market date
    generated_at: str  # UTC ISO timestamp
    score: int
    level: str  # NORMAL | ELEVATED | HIGH
    exposure_multiplier: float  # 1.0 | 0.5 | 0.0
    signals: tuple[SignalReading, ...]
    vix_term: dict[str, Any] | None = None
    cftc_positioning: tuple[dict[str, Any], ...] = ()
    macro_context: tuple[dict[str, Any], ...] = ()


def grade_value(value: float | None, amber: float, red: float, *, higher_is_worse: bool = True) -> int:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return GREEN
    if higher_is_worse:
        return RED if value >= red else (AMBER if value >= amber else GREEN)
    return RED if value <= red else (AMBER if value <= amber else GREEN)


def level_and_multiplier(score: int) -> tuple[str, float]:
    if score >= 7:
        return "HIGH", 0.0
    if score >= 4:
        return "ELEVATED", 0.5
    return "NORMAL", 1.0


def _last_valid(series: pd.Series | None) -> float | None:
    if series is None:
        return None
    clean = series.dropna()
    return float(clean.iloc[-1]) if not clean.empty else None


def _diff_63(series: pd.Series | None) -> float | None:
    if series is None:
        return None
    clean = series.dropna()
    if len(clean) <= 63:
        return None
    return float(clean.iloc[-1] - clean.iloc[-64])


def _evaluate_macro_context(fred: pd.DataFrame) -> tuple[dict[str, Any], ...]:
    """Grade optional FRED macro-context series (yield curve, NFCI, Sahm rule) when present."""
    if fred.empty:
        return ()
    specs = (
        ("T10Y2Y", "Curve 10Y-2Y", lambda v: ("inverted" if v < 0 else "positive", v < 0)),
        ("T10Y3M", "Curve 10Y-3M", lambda v: ("inverted" if v < 0 else "positive", v < 0)),
        ("NFCI", "Chicago Fed NFCI", lambda v: ("tighter than avg" if v > 0 else "looser than avg", v > 0)),
        ("SAHMREALTIME", "Sahm rule", lambda v: ("triggered" if v >= 0.50 else "not triggered", v >= 0.50)),
    )
    out: list[dict[str, Any]] = []
    for sid, label, rule_fn in specs:
        if sid not in fred.columns:
            continue
        clean = fred[sid].dropna()
        if clean.empty:
            continue
        val = float(clean.iloc[-1])
        state, is_red = rule_fn(val)
        out.append({
            "id": sid,
            "name": label,
            "value": round(val, 2),
            "state": state,
            "flag": "RED" if is_red else "ok",
            "as_of": str(pd.Timestamp(clean.index[-1]).date()),
        })
    return tuple(out)


def evaluate_signals(
    prices: pd.DataFrame,
    fred: pd.DataFrame,
    *,
    as_of: str | None = None,
    vix_term: Any = None,
    cftc_positioning: Any = None,
) -> CrashMonitorSnapshot:
    """Evaluate all 8 fixed-threshold market/credit crash signals (pure, no network I/O)."""
    if as_of is None:
        idx = prices.index if not prices.empty else fred.index
        as_of = str(pd.Timestamp(idx[-1]).date()) if len(idx) else dt.date.today().isoformat()

    readings: list[SignalReading] = []

    def _col(df: pd.DataFrame, name: str) -> pd.Series | None:
        return df[name] if name in df.columns else None

    # M1 High-yield OAS
    hy = _col(fred, "BAMLH0A0HYM2")
    hy_lvl, hy_chg = _last_valid(hy), _diff_63(hy)
    s1 = max(grade_value(hy_chg, 0.75, 1.50), grade_value(hy_lvl, 5.0, 6.5))
    r1 = f"{hy_lvl:.2f}% ({hy_chg:+.2f} pts/3mo)" if (hy_lvl is not None and hy_chg is not None) else (
        f"{hy_lvl:.2f}%" if hy_lvl is not None else "missing"
    )
    readings.append(SignalReading("M1", "High-yield spread (HY OAS)", STATUS_LABEL[s1], s1, r1, "AMBER +0.75/3mo or >=5.0%; RED +1.50 or >=6.5%"))

    # M2 CCC OAS
    ccc = _col(fred, "BAMLH0A3HYC")
    ccc_lvl, ccc_chg = _last_valid(ccc), _diff_63(ccc)
    s2 = grade_value(ccc_chg, 1.50, 3.00)
    r2 = f"{ccc_lvl:.2f}% ({ccc_chg:+.2f} pts/3mo)" if (ccc_lvl is not None and ccc_chg is not None) else "missing"
    readings.append(SignalReading("M2", "CCC credit spread", STATUS_LABEL[s2], s2, r2, "AMBER +1.50/3mo; RED +3.00"))

    # M3 BBB OAS
    bbb = _col(fred, "BAMLC0A4CBBB")
    bbb_lvl, bbb_chg = _last_valid(bbb), _diff_63(bbb)
    s3 = grade_value(bbb_chg, 0.30, 0.60)
    r3 = f"{bbb_lvl:.2f}% ({bbb_chg:+.2f} pts/3mo)" if (bbb_lvl is not None and bbb_chg is not None) else "missing"
    readings.append(SignalReading("M3", "BBB credit spread", STATUS_LABEL[s3], s3, r3, "AMBER +0.30/3mo; RED +0.60"))

    # M4 AI borrower stocks drawdown from 1-year high
    dds: list[float] = []
    for sym in AI_BORROWERS:
        ser = _col(prices, sym)
        if ser is not None:
            clean = ser.dropna()
            if len(clean) >= 60:
                hi = float(clean.iloc[-252:].max())
                if hi > 0:
                    dds.append(float(clean.iloc[-1]) / hi - 1.0)
    avg_dd = float(np.mean(dds)) if dds else None
    s4 = grade_value(avg_dd, -0.30, -0.50, higher_is_worse=False)
    r4 = f"{avg_dd * 100:+.1f}% avg vs 1y high (n={len(dds)})" if avg_dd is not None else "missing"
    readings.append(SignalReading("M4", "AI borrower drawdown", STATUS_LABEL[s4], s4, r4, "AMBER <=-30%; RED <=-50%"))

    # M5 Semis leadership: SMH/QQQ vs 200d SMA & NVDA vs 200d SMA
    smh, qqq, nvda = _col(prices, "SMH"), _col(prices, "QQQ"), _col(prices, "NVDA")
    smh_weak = False
    nvda_weak = False
    parts_m5: list[str] = []
    if smh is not None and qqq is not None:
        ratio = (smh / qqq).dropna()
        if len(ratio) >= 200:
            ma = float(ratio.rolling(200).mean().iloc[-1])
            pct = (float(ratio.iloc[-1]) / ma - 1.0) * 100.0
            smh_weak = pct < 0
            parts_m5.append(f"SMH/QQQ {pct:+.1f}% vs 200d")
    if nvda is not None:
        clean = nvda.dropna()
        if len(clean) >= 200:
            ma = float(clean.rolling(200).mean().iloc[-1])
            pct = (float(clean.iloc[-1]) / ma - 1.0) * 100.0
            nvda_weak = pct < 0
            parts_m5.append(f"NVDA {pct:+.1f}% vs 200d")
    s5 = RED if (smh_weak and nvda_weak) else (AMBER if (smh_weak or nvda_weak) else GREEN)
    readings.append(SignalReading("M5", "Semis leadership", STATUS_LABEL[s5], s5, ", ".join(parts_m5) or "missing", "AMBER 1 below 200d; RED both"))

    # M6 Mag 7 breadth (# above 200d SMA)
    above_count = 0
    evaluated = 0
    for sym in MAG7:
        ser = _col(prices, sym)
        if ser is not None:
            clean = ser.dropna()
            if len(clean) >= 200:
                evaluated += 1
                if float(clean.iloc[-1]) > float(clean.rolling(200).mean().iloc[-1]):
                    above_count += 1
    s6 = grade_value(float(above_count) if evaluated >= 5 else None, 4.0, 2.0, higher_is_worse=False)
    r6 = f"{above_count}/{evaluated} above 200d SMA" if evaluated else "missing"
    readings.append(SignalReading("M6", "Mag 7 breadth", STATUS_LABEL[s6], s6, r6, "AMBER <=4; RED <=2"))

    # M7 Rate shock (10y yield 3mo jump, MOVE)
    dgs10 = _col(fred, "DGS10")
    y_chg = _diff_63(dgs10)
    move_lvl = _last_valid(_col(prices, "^MOVE"))
    s7 = max(grade_value(y_chg, 0.50, 0.90), grade_value(move_lvl, 120.0, 150.0))
    p7: list[str] = []
    if y_chg is not None:
        p7.append(f"10Y {y_chg:+.2f} pts/3mo")
    if move_lvl is not None:
        p7.append(f"MOVE {move_lvl:.1f}")
    readings.append(SignalReading("M7", "Rate shock", STATUS_LABEL[s7], s7, ", ".join(p7) or "missing", "AMBER +0.50/3mo or MOVE>=120; RED +0.90 or >=150"))

    vix_term_dict: dict[str, Any] | None = None
    if vix_term is not None:
        vix_term_dict = asdict(vix_term) if not isinstance(vix_term, dict) else dict(vix_term)
    cftc_tuple: tuple[dict[str, Any], ...] = ()
    if cftc_positioning:
        cftc_tuple = tuple(
            asdict(item) if not isinstance(item, dict) else dict(item)
            for item in cftc_positioning
        )

    # M8 VIX (+ Cboe VIX/VIX3M backwardation check when available)
    vix_lvl = _last_valid(_col(prices, "^VIX"))
    if vix_lvl is None and vix_term_dict is not None and vix_term_dict.get("vix") is not None:
        vix_lvl = float(vix_term_dict["vix"])
    s8 = grade_value(vix_lvl, 25.0, 35.0)
    r8 = f"VIX {vix_lvl:.1f}" if vix_lvl is not None else "missing"
    t8 = "AMBER >=25; RED >=35"
    if vix_term_dict is not None:
        ratio = vix_term_dict.get("ratio_vix_3m")
        shape = str(vix_term_dict.get("shape") or "")
        backw = bool(vix_term_dict.get("backwardation")) or (ratio is not None and float(ratio) > 1.0)
        if backw:
            s8 = max(s8, AMBER)
        if ratio is not None:
            suffix = f"VIX/3M {float(ratio):.2f} ({shape})" if shape else f"VIX/3M {float(ratio):.2f}"
            r8 = f"{r8}, {suffix}" if r8 != "missing" else suffix
        t8 = "AMBER >=25 or VIX/3M>1.0; RED >=35"
    readings.append(SignalReading("M8", "Volatility (VIX)", STATUS_LABEL[s8], s8, r8, t8))

    total_score = sum(r.score for r in readings)
    level, mult = level_and_multiplier(total_score)
    return CrashMonitorSnapshot(
        as_of=as_of,
        generated_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        score=total_score,
        level=level,
        exposure_multiplier=mult,
        signals=tuple(readings),
        vix_term=vix_term_dict,
        cftc_positioning=cftc_tuple,
        macro_context=_evaluate_macro_context(fred),
    )


def fetch_fred_series(series_id: str, timeout_s: float = 15.0) -> pd.Series:
    """Fetch a public FRED daily CSV series (no API key required)."""
    url = FRED_CSV_URL.format(series_id=series_id)
    req = Request(url, headers={"User-Agent": "trading-agent/1.0"})
    with urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    df = pd.read_csv(io.StringIO(raw))
    if df.shape[1] < 2:
        return pd.Series(dtype=float, name=series_id)
    dates = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    vals = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    ser = pd.Series(vals.to_numpy(), index=dates, name=series_id).dropna()
    return ser[~ser.index.duplicated(keep="last")].sort_index()


def fetch_live_snapshot(lookback_days: int = 420, *, include_extra_feeds: bool = True) -> CrashMonitorSnapshot:
    """Download latest FRED credit/rate series + Yahoo market closes (+ Cboe/CFTC) and score M1-M8."""
    import yfinance as yf

    start = (dt.date.today() - dt.timedelta(days=lookback_days)).isoformat()
    tickers = list(dict.fromkeys(MARKET_TICKERS))
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].copy()
    prices = prices.sort_index()

    fred_cols: dict[str, pd.Series] = {}
    series_list = FRED_SERIES + (MACRO_CONTEXT_FRED_SERIES if include_extra_feeds else ())
    for sid in series_list:
        try:
            fred_cols[sid] = fetch_fred_series(sid)
        except Exception:
            continue
    fred = pd.DataFrame(fred_cols).sort_index() if fred_cols else pd.DataFrame()

    vix_term = None
    cftc_pos = None
    if include_extra_feeds:
        from trader.market_feeds import fetch_cftc_positioning, fetch_vix_term_structure

        try:
            vix_term = fetch_vix_term_structure()
        except Exception:
            vix_term = None
        try:
            cftc_pos = fetch_cftc_positioning()
        except Exception:
            cftc_pos = None

    return evaluate_signals(prices, fred, vix_term=vix_term, cftc_positioning=cftc_pos)


def save_snapshot(snap: CrashMonitorSnapshot, path: Path = CRASH_MONITOR_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "as_of": snap.as_of,
        "generated_at": snap.generated_at,
        "score": snap.score,
        "level": snap.level,
        "exposure_multiplier": snap.exposure_multiplier,
        "signals": [asdict(s) for s in snap.signals],
    }
    if snap.vix_term is not None:
        payload["vix_term"] = snap.vix_term
    if snap.cftc_positioning:
        payload["cftc_positioning"] = list(snap.cftc_positioning)
    if snap.macro_context:
        payload["macro_context"] = list(snap.macro_context)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_snapshot(
    path: Path = CRASH_MONITOR_FILE,
    *,
    max_age_days: int | None = DEFAULT_MAX_AGE_DAYS,
    now: dt.datetime | None = None,
) -> CrashMonitorSnapshot | None:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text())
        sigs = tuple(SignalReading(**s) for s in raw.get("signals", []))
        snap = CrashMonitorSnapshot(
            as_of=str(raw["as_of"]),
            generated_at=str(raw["generated_at"]),
            score=int(raw["score"]),
            level=str(raw["level"]),
            exposure_multiplier=float(raw["exposure_multiplier"]),
            signals=sigs,
            vix_term=raw.get("vix_term"),
            cftc_positioning=tuple(raw.get("cftc_positioning") or ()),
            macro_context=tuple(raw.get("macro_context") or ()),
        )
    except Exception:
        return None
    if max_age_days is not None:
        try:
            gen = dt.datetime.fromisoformat(snap.generated_at)
            if gen.tzinfo is None:
                gen = gen.replace(tzinfo=dt.timezone.utc)
            ref = now or dt.datetime.now(dt.timezone.utc)
            if (ref - gen) > dt.timedelta(days=max_age_days):
                return None
        except Exception:
            return None
    return snap


def current_exposure_multiplier(
    path: Path = CRASH_MONITOR_FILE,
    *,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
) -> tuple[float, CrashMonitorSnapshot | None]:
    """Return (multiplier, snapshot). Fails open to 1.0 if snapshot is missing or stale."""
    snap = load_snapshot(path, max_age_days=max_age_days)
    if snap is None:
        return 1.0, None
    return snap.exposure_multiplier, snap


def render_snapshot(snap: CrashMonitorSnapshot) -> str:
    lines = [
        f"Macro / Credit Crash Monitor — as of {snap.as_of} (generated {snap.generated_at})",
        f"Regime: {snap.level}  |  Score: {snap.score}/16  |  Long-equity exposure cap: {snap.exposure_multiplier:.1f}x",
        "",
        f"{'ID':<4} {'Status':<7} {'Signal':<28} {'Reading':<34} {'Thresholds'}",
    ]
    for s in snap.signals:
        lines.append(f"{s.id:<4} {s.status:<7} {s.name:<28} {s.reading:<34} {s.thresholds}")

    if snap.vix_term:
        vt = snap.vix_term
        parts = []
        if vt.get("vix9d") is not None:
            parts.append(f"VIX9D {vt['vix9d']:.2f}")
        parts.extend([f"VIX {vt['vix']:.2f}", f"VIX3M {vt['vix3m']:.2f}"])
        if vt.get("vix6m") is not None:
            parts.append(f"VIX6M {vt['vix6m']:.2f}")
        if vt.get("vvix") is not None:
            parts.append(f"VVIX {vt['vvix']:.2f}")
        lines.extend([
            "",
            f"VIX Term Structure (Cboe, {vt.get('as_of', '')})",
            f"  {' | '.join(parts)} -> {vt.get('shape', '')} (VIX/3M {vt.get('ratio_vix_3m', 0.0):.3f}, {vt.get('pctile_vix_3m_3y', 0.0):.0f}th pctile)",
        ])

    if snap.cftc_positioning:
        lines.extend(["", "CFTC Leveraged Funds Positioning"])
        for row in snap.cftc_positioning:
            pct = float(row.get("pctile_3y", 50.0))
            flag = row.get("extreme") or ("LONG_CROWDED" if pct >= 90.0 else ("SHORT_CROWDED" if pct <= 10.0 else ""))
            flag_txt = f" [{flag}]" if flag else ""
            lines.append(
                f"  {str(row.get('market', '')):<22} net {int(row.get('net', 0)):>+9,} "
                f"(wk {int(row.get('net_wk_chg', 0)):>+7,}, {float(row.get('net_pct_oi', 0.0)):>+5.1f}% OI, "
                f"{pct:.0f}th pctile){flag_txt}"
            )

    if snap.macro_context:
        lines.extend(["", "FRED Macro Context"])
        for item in snap.macro_context:
            lines.append(
                f"  {str(item.get('name', '')):<18} {float(item.get('value', 0.0)):>+7.2f}  "
                f"{str(item.get('state', '')):<18} [{item.get('flag', 'ok')}]"
            )
    return "\n".join(lines)
