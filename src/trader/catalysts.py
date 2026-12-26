"""Tactical event-driven catalyst sleeve & multi-source live catalyst scanner.

Tracks breaking corporate/macro catalysts (M&A deal breaks, SEC 8-K/13D/Form 4 filings,
lockup cliffs, prediction-market probability shocks, news bursts) in catalysts.json.
Every tactical setup requires an explicit thesis, entry rule, hard stop %, target %,
expiry date, and size capped at MAX_TACTICAL_SIZE. Owner approval is required before
moving from proposed -> approved.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

CATALYSTS_FILE = Path("catalysts.json")
MAX_TACTICAL_SIZE = 0.20  # hard cap on single tactical event bet (fraction of MAX_POSITION_USD)
MAX_STOP_PCT = 25.0
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "trading-agent (contact@example.com)")

ARCHETYPES = frozenset({
    "deal_break",
    "ma_announcement",
    "activist_13d",
    "insider_cluster",
    "lockup_expiry",
    "spinoff",
    "earnings_shock",
    "regulatory_shock",
    "buyback",
    "exec_change",
    "prediction_market_shift",
    "news_shock",
    "short_volume_spike",
    "institutional_13f",
    "odd_lot_tender",
    "spinoff_form10",
})

DIRECTIONS = frozenset({"long", "short_via_inverse"})
OPEN_CATALYST_STATUSES = frozenset({"detected", "proposed", "approved", "active"})

CATALYST_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "detected": ("proposed", "rejected", "expired"),
    "proposed": ("approved", "rejected", "expired"),
    "approved": ("active", "rejected", "expired"),
    "active": ("closed", "expired"),
    "closed": (),
    "expired": (),
    "rejected": (),
}

# Liquid inverse ETF proxies so bearish catalysts can be traded long-only on Alpaca paper.
INVERSE_PROXIES: dict[str, str] = {
    "TSLA": "TSLQ",
    "NVDA": "NVDS",
    "AAPL": "AAPD",
    "AMZN": "AMZD",
    "META": "METD",
    "MSFT": "MSFD",
    "GOOGL": "GGLS",
    "COIN": "CONI",
    "MSTR": "MSTZ",
    "PLTR": "PLTZ",
    "QQQ": "PSQ",
    "SPY": "SH",
    "IWM": "RWM",
    "DIA": "DOG",
    "TLT": "TBF",
    "SMH": "SOXS",
    "ARKK": "SARK",
    "XLF": "FAZ",
}

_HEADLINE_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "deal_break",
        "short_via_inverse",
        re.compile(
            r"\b(merger talks? (fail|collaps|end|stall|halt|break)[a-z]*|deal (breaks?|collaps[a-z]*|terminat[a-z]*|scrapp[a-z]*|abandon[a-z]*|fail[a-z]*)|walk(s|ed|ing)? away from|calls? off (merger|deal|talks?)|blocks? (merger|acquisition|deal))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ma_announcement",
        "long",
        re.compile(
            r"\b(agrees? to (acquire|buy)|to acquire|takeover bid|buyout offer|merger talks?|explores? sale|strategic alternatives)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "activist_13d",
        "long",
        re.compile(r"\b(activist|13d|takes? \d+(\.\d+)?% stake|pushes? for (sale|breakup|board seats))\b", re.IGNORECASE),
    ),
    (
        "lockup_expiry",
        "short_via_inverse",
        re.compile(r"\b(lock-?up expir[a-z]*|shares? unlock[a-z]*|insider selling cliff|secondary offering)\b", re.IGNORECASE),
    ),
    (
        "spinoff",
        "long",
        re.compile(r"\b(spin-?off|carve-?out|splits? into two|divests? unit)\b", re.IGNORECASE),
    ),
    (
        "buyback",
        "long",
        re.compile(r"\b(share repurchase|buyback|tender offer)\b", re.IGNORECASE),
    ),
    (
        "exec_change",
        "short_via_inverse",
        re.compile(r"\b((ceo|cfo) (resign[a-z]*|steps? down|exits?|fired|ousted|departs?)|abrupt (ceo|cfo))\b", re.IGNORECASE),
    ),
    (
        "regulatory_shock",
        "short_via_inverse",
        re.compile(
            r"\b(doj (sues?|probe|antitrust)|ftc (sues?|blocks?|probe)|sec (probe|subpoena|charges?)|fda (rejects?|complete response|crl|approves?)|tariff (hike|exemption))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "earnings_shock",
        "long",
        re.compile(r"\b(raises? guidance|cuts? guidance|slashes? outlook|preliminary revenue|earnings (beat|miss))\b", re.IGNORECASE),
    ),
)

_FINANCE_MARKET_RE = re.compile(
    r"\b(fed|fomc|rate cut|rate hike|cpi|inflation|recession|tariff|merger|acquire|acquisition|ipo|spacex|tesla|nvidia|apple|microsoft|openai|anthropic|s&p 500|nasdaq|treasury|oil|gold|antitrust|sec|fda)\b",
    re.IGNORECASE,
)

_ENTITY_TICKER_HINTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\btesla\b", re.IGNORECASE), "TSLA"),
    (re.compile(r"\bspacex\b", re.IGNORECASE), "SPCX"),
    (re.compile(r"\bnvidia\b", re.IGNORECASE), "NVDA"),
    (re.compile(r"\bapple\b", re.IGNORECASE), "AAPL"),
    (re.compile(r"\bmicrosoft\b", re.IGNORECASE), "MSFT"),
    (re.compile(r"\bamazon\b", re.IGNORECASE), "AMZN"),
    (re.compile(r"\bmeta\b", re.IGNORECASE), "META"),
    (re.compile(r"\b(google|alphabet)\b", re.IGNORECASE), "GOOGL"),
    (re.compile(r"\b(fed|fomc|cpi|inflation|recession|s&p 500)\b", re.IGNORECASE), "SPY"),
    (re.compile(r"\bnasdaq\b", re.IGNORECASE), "QQQ"),
    (re.compile(r"\btreasury\b", re.IGNORECASE), "TLT"),
    (re.compile(r"\bgold\b", re.IGNORECASE), "GLD"),
    (re.compile(r"\boil\b", re.IGNORECASE), "USO"),
)


def _infer_tickers(text: str) -> tuple[str, ...]:
    found = [ticker for pat, ticker in _ENTITY_TICKER_HINTS if pat.search(text)]
    return tuple(dict.fromkeys(found))


class CatalystError(ValueError):
    pass


@dataclass(frozen=True)
class Catalyst:
    id: str
    created: str  # YYYY-MM-DD
    symbol: str  # underlying symbol impacted by the event
    instrument: str  # traded ticker (same as symbol for long, inverse ETF for short_via_inverse)
    direction: str  # "long" or "short_via_inverse"
    archetype: str
    headline: str
    source: str
    thesis: str
    entry_rule: str
    stop_pct: float  # positive percent stop loss, e.g. 4.0
    target_pct: float  # positive percent target, e.g. 10.0
    expires: str  # YYYY-MM-DD mandatory time stop
    size: float  # fraction of MAX_POSITION_USD, capped at MAX_TACTICAL_SIZE
    status: str = "proposed"
    note: str = ""


@dataclass(frozen=True)
class CatalystAction:
    target: float  # desired position fraction (0.0 or catalyst.size)
    next_status: str | None = None  # status transition to persist after order (or immediately if no order)
    reason: str = ""


def _today_rth_bars(bars: "Any", today: dt.date) -> "Any":
    """Slice today's RTH (09:30-16:00 ET) bars from an ET-localized OHLCV DataFrame."""
    local = bars[bars.index.date == today]
    if local.empty:
        return local
    times = local.index.time
    return local[(times >= dt.time(9, 30)) & (times < dt.time(16, 0))]


def evaluate_catalyst(
    catalyst: Catalyst,
    bars_15m: "Any",
    *,
    now_et: "Any",
    position_qty: float,
    avg_entry_price: float = 0.0,
    last_price: float = 0.0,
) -> CatalystAction:
    """Pure, deterministic Track B signal + stop/target/expiry evaluator.

    - For `approved` catalysts: enters (target = catalyst.size) during RTH 09:45-15:45 ET once
      a completed 15m bar closes above BOTH today's opening-range high (09:30-09:45) and session VWAP.
    - For `active` catalysts: exits flat (target = 0.0) on hard stop (-stop_pct%), take-profit
      (+target_pct%), or expiry (after expires date, or >= 15:45 ET on expires date).
    """
    today = now_et.date()
    expires = dt.date.fromisoformat(catalyst.expires)
    now_t = now_et.time()

    if catalyst.status == "active":
        if position_qty <= 0:
            return CatalystAction(0.0, "closed", "position closed externally")
        px = last_price if last_price > 0 else (float(bars_15m["Close"].iloc[-1]) if not bars_15m.empty else 0.0)
        pnl_pct = ((px / avg_entry_price) - 1.0) * 100.0 if (avg_entry_price > 0 and px > 0) else 0.0
        if avg_entry_price > 0 and pnl_pct <= -catalyst.stop_pct:
            return CatalystAction(0.0, "closed", f"stop hit ({pnl_pct:+.2f}% <= -{catalyst.stop_pct:g}%)")
        if avg_entry_price > 0 and pnl_pct >= catalyst.target_pct:
            return CatalystAction(0.0, "closed", f"target hit ({pnl_pct:+.2f}% >= +{catalyst.target_pct:g}%)")
        if today > expires or (today == expires and now_t >= dt.time(15, 45)):
            return CatalystAction(0.0, "expired", f"expiry exit ({pnl_pct:+.2f}%)")
        return CatalystAction(catalyst.size, None, f"hold ({pnl_pct:+.2f}%)")

    if catalyst.status == "approved":
        if today > expires or (today == expires and now_t >= dt.time(15, 45)):
            return CatalystAction(0.0, "expired", "expired before entry")
        if position_qty > 0:
            return CatalystAction(catalyst.size, "active", "position already open")
        if not (dt.time(9, 45) <= now_t < dt.time(15, 45)):
            return CatalystAction(0.0, None, "outside RTH entry window")
        day_bars = _today_rth_bars(bars_15m, today)
        if len(day_bars) < 2:
            return CatalystAction(0.0, None, "waiting for opening range + confirmation bar")
        orh = float(day_bars["High"].iloc[0])
        vol = day_bars["Volume"].clip(lower=0.0)
        vwap = float((day_bars["Close"] * vol).sum() / vol.sum()) if float(vol.sum()) > 0 else float(day_bars["Close"].mean())
        close = float(day_bars["Close"].iloc[-1])
        if close > orh and close > vwap:
            return CatalystAction(catalyst.size, "active", f"breakout close {close:.2f} > ORH {orh:.2f} & VWAP {vwap:.2f}")
        return CatalystAction(0.0, None, f"waiting (close {close:.2f}, ORH {orh:.2f}, VWAP {vwap:.2f})")

    return CatalystAction(0.0, None, f"status {catalyst.status} inactive")


@dataclass(frozen=True)
class ScannedCatalyst:
    source_kind: str  # "alpaca_news" | "sec_edgar" | "polymarket" | "kalshi" | "sec_form4" | "finra_short_vol" | "sec_13f"
    timestamp: str
    symbols: tuple[str, ...]
    archetype: str
    direction: str
    headline: str
    url: str
    detail: str = ""


DEFAULT_JEV_MODEL = "jev-latest"
DEFAULT_JEV_MIN_CONFIDENCE = 0.70

_JEV_ARCHETYPE_CRITERIA: dict[str, str] = {
    "deal_break": "M&A talks fail, collapse, are blocked by regulators, or a deal is terminated.",
    "ma_announcement": "Company agrees to acquire or be acquired, receives a buyout/takeover bid, or explores a sale.",
    "activist_13d": "Activist investor discloses a stake (e.g. 13D) or pushes for a sale, breakup, or board seats.",
    "insider_cluster": "Notable cluster of insider buying or selling by executives or directors.",
    "lockup_expiry": "IPO/post-listing lockup expiration, share unlock, or large secondary offering.",
    "spinoff": "Corporate spinoff, carve-out, or business-unit breakup.",
    "earnings_shock": "Major earnings beat/miss, profit warning, or significant guidance raise/cut.",
    "regulatory_shock": "FDA approval/rejection/clinical halt, SEC/DOJ enforcement, antitrust suit, or tariff shock.",
    "buyback": "Large share repurchase authorization or accelerated buyback program.",
    "exec_change": "Sudden CEO/CFO departure, resignation, ouster, or high-profile replacement.",
    "news_shock": "Other material breaking corporate or macro event likely to move the stock sharply.",
    "short_volume_spike": "FINRA Reg SHO daily short-sale volume ratio spikes or drops sharply vs 20-day norm.",
    "institutional_13f": "Consensus institutional accumulation or exit across major SEC 13F-HR filers.",
    "odd_lot_tender": "Tender offer with odd-lot priority (<=99 shares exempt from proration).",
    "spinoff_form10": "Form 10 spin-off registration creating potential forced institutional selling post-distribution.",
}

_JEV_DIRECTION_CRITERIA: dict[str, str] = {
    "long": "Net bullish / positive near-term price catalyst for the primary company.",
    "short_via_inverse": "Net bearish / negative near-term price catalyst for the primary company.",
}


def _jev_enabled() -> bool:
    return bool(os.getenv("TYPESAFE_API_KEY", "").strip())


def _jev_min_confidence(override: float | None = None) -> float:
    if override is not None:
        return override
    raw = os.getenv("JEV_CATALYST_MIN_CONFIDENCE", "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            log.warning("Invalid JEV_CATALYST_MIN_CONFIDENCE=%r; using %.2f", raw, DEFAULT_JEV_MIN_CONFIDENCE)
    return DEFAULT_JEV_MIN_CONFIDENCE


def _classify_headline_regex(text: str) -> tuple[str, str] | None:
    """Pure deterministic regex fallback for headline catalyst classification."""
    for archetype, direction, pattern in _HEADLINE_RULES:
        if pattern.search(text):
            # FDA approval or guidance raise flips direction to long
            if archetype == "regulatory_shock" and re.search(r"\b(fda approves?|tariff exemption)\b", text, re.IGNORECASE):
                return archetype, "long"
            if archetype == "earnings_shock" and re.search(r"\b(cuts? guidance|slashes? outlook|earnings miss)\b", text, re.IGNORECASE):
                return archetype, "short_via_inverse"
            return archetype, direction
    return None


def classify_headline_jev(
    text: str,
    *,
    min_confidence: float | None = None,
    client: Any = None,
    model: str | None = None,
    timeout: float = 10.0,
) -> tuple[str, str] | None:
    """Classify a headline using TypeSafe AI's Jev decision model.

    Returns (archetype, direction) when is_catalyst probability and both choice confidences
    meet `min_confidence`; returns None if Jev rejects the headline as non-catalyst/uncertain.
    """
    if not text or not text.strip():
        return None
    from typesafe_sdk import Choice, Noul, TypeSafeClient

    threshold = _jev_min_confidence(min_confidence)
    resolved_model = model or os.getenv("JEV_MODEL", "").strip() or DEFAULT_JEV_MODEL
    questions = {
        "is_catalyst": Noul(
            instructions="The headline describes a specific, actionable corporate or macro trading catalyst (not routine market commentary or recaps)."
        ),
        "archetype": Choice(
            instructions="Select the single best matching catalyst archetype.",
            criteria=_JEV_ARCHETYPE_CRITERIA,
        ),
        "direction": Choice(
            instructions="Select the likely near-term equity price direction for the primary company.",
            criteria=_JEV_DIRECTION_CRITERIA,
        ),
    }
    ctx = nullcontext(client) if client is not None else TypeSafeClient()
    with ctx as ts_client:
        res = ts_client.system_one(
            state={"headline": text.strip()},
            questions=questions,
            model=resolved_model,
            timeout=timeout,
        )

    is_cat = res.nouls.get("is_catalyst")
    arch = res.choices.get("archetype")
    direc = res.choices.get("direction")
    if is_cat is None or arch is None or direc is None:
        return None
    if is_cat.noul < threshold or arch.confidence < threshold or direc.confidence < threshold:
        return None
    if arch.choice not in ARCHETYPES or direc.choice not in DIRECTIONS:
        return None
    return arch.choice, direc.choice


def classify_headline(
    text: str,
    *,
    use_jev: bool | None = None,
    jev_client: Any = None,
    min_confidence: float | None = None,
) -> tuple[str, str] | None:
    """Return (archetype, suggested_direction) if headline matches a high-impact catalyst.

    Uses TypeSafe AI Jev when `TYPESAFE_API_KEY` is configured (or `jev_client` is passed),
    falling back to deterministic regex rules if Jev is unconfigured or errors.
    """
    if not text or not text.strip():
        return None
    should_use_jev = use_jev if use_jev is not None else (jev_client is not None or _jev_enabled())
    if should_use_jev:
        try:
            return classify_headline_jev(text, min_confidence=min_confidence, client=jev_client)
        except Exception as error:
            log.warning("Jev headline classification failed; falling back to regex: %s", error)
    return _classify_headline_regex(text)


def suggest_instrument(symbol: str, direction: str) -> str:
    """Map (symbol, direction) to a tradable long-only ticker (inverse proxy when bearish)."""
    sym = symbol.upper().strip()
    if direction == "short_via_inverse":
        return INVERSE_PROXIES.get(sym, sym)
    return sym


def _validate_catalyst(item: Catalyst) -> Catalyst:
    if not item.id.strip() or not item.headline.strip():
        raise CatalystError("catalyst needs an id and headline")
    if not item.thesis.strip() or not item.entry_rule.strip():
        raise CatalystError("catalyst must state thesis and mechanical entry_rule")
    if item.direction not in DIRECTIONS:
        raise CatalystError(f"direction must be one of {sorted(DIRECTIONS)}; got {item.direction!r}")
    if item.archetype not in ARCHETYPES:
        raise CatalystError(f"archetype must be one of {sorted(ARCHETYPES)}; got {item.archetype!r}")
    if not 0 < item.stop_pct <= MAX_STOP_PCT:
        raise CatalystError(f"stop_pct must be in (0, {MAX_STOP_PCT:g}]; got {item.stop_pct}")
    if item.target_pct <= 0:
        raise CatalystError(f"target_pct must be positive; got {item.target_pct}")
    if not 0 < item.size <= MAX_TACTICAL_SIZE:
        raise CatalystError(f"tactical size must be in (0, {MAX_TACTICAL_SIZE:.2f}]; got {item.size}")
    if item.status not in CATALYST_TRANSITIONS:
        raise CatalystError(f"unknown status {item.status!r}")
    try:
        created_d = dt.date.fromisoformat(item.created)
        expires_d = dt.date.fromisoformat(item.expires)
    except ValueError as error:
        raise CatalystError(f"created and expires must be YYYY-MM-DD: {error}") from error
    if expires_d < created_d:
        raise CatalystError(f"expires ({item.expires}) cannot be before created ({item.created})")
    return replace(
        item,
        symbol=item.symbol.upper().strip(),
        instrument=item.instrument.upper().strip(),
    )


def load_catalysts(path: Path = CATALYSTS_FILE) -> tuple[Catalyst, ...]:
    if not path.exists():
        return ()
    try:
        raw = json.loads(path.read_text())
        return tuple(Catalyst(**item) for item in raw)
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise CatalystError(f"cannot read {path}: {error}") from error


def save_catalysts(path: Path, catalysts: tuple[Catalyst, ...]) -> None:
    path.write_text(json.dumps([asdict(c) for c in catalysts], indent=2) + "\n")


def add_catalyst(
    catalysts: tuple[Catalyst, ...],
    item: Catalyst,
    *,
    allow_duplicate_symbol: bool = False,
) -> tuple[Catalyst, ...]:
    clean = _validate_catalyst(item)
    if any(existing.id == clean.id for existing in catalysts):
        raise CatalystError(f"catalyst {clean.id!r} already exists")
    if not allow_duplicate_symbol and clean.status in OPEN_CATALYST_STATUSES:
        dup = next(
            (
                existing
                for existing in catalysts
                if existing.status in OPEN_CATALYST_STATUSES
                and existing.symbol == clean.symbol
                and existing.direction == clean.direction
            ),
            None,
        )
        if dup is not None:
            raise CatalystError(
                f"open catalyst {dup.id!r} [{dup.status}] already exists for {clean.symbol} ({clean.direction}); "
                "expire/reject it or pass --allow-duplicate"
            )
    return (*catalysts, clean)


def set_catalyst_status(
    catalysts: tuple[Catalyst, ...], catalyst_id: str, status: str, note: str = ""
) -> tuple[Catalyst, ...]:
    current = next((c for c in catalysts if c.id == catalyst_id), None)
    if current is None:
        raise CatalystError(f"no catalyst with id {catalyst_id!r}")
    allowed = CATALYST_TRANSITIONS.get(current.status, ())
    if status not in allowed:
        raise CatalystError(
            f"catalyst {catalyst_id!r} is {current.status}; allowed transitions: {', '.join(allowed) or 'none'}"
        )
    updated = replace(current, status=status, note=note or current.note)
    return tuple(updated if c.id == catalyst_id else c for c in catalysts)


def expire_catalysts(
    catalysts: tuple[Catalyst, ...], today: dt.date | None = None
) -> tuple[tuple[Catalyst, ...], list[str]]:
    """Mark any open catalyst past its `expires` date as `expired`."""
    ref = today or dt.date.today()
    expired_ids: list[str] = []
    out: list[Catalyst] = []
    for c in catalysts:
        if c.status in ("detected", "proposed", "approved", "active") and dt.date.fromisoformat(c.expires) < ref:
            expired_ids.append(c.id)
            out.append(replace(c, status="expired", note=c.note or f"expired on {ref.isoformat()}"))
        else:
            out.append(c)
    return tuple(out), expired_ids


# --- live free-feed scanners ------------------------------------------------


def _open_jev_client() -> Any:
    if not _jev_enabled():
        return nullcontext(None)
    try:
        from typesafe_sdk import TypeSafeClient

        return TypeSafeClient()
    except Exception as error:
        log.warning("Could not initialize TypeSafeClient; using regex classifier: %s", error)
        return nullcontext(None)


def scan_alpaca_news(symbols: list[str] | None = None, hours: int = 24, limit: int = 50) -> list[ScannedCatalyst]:
    """Scan Alpaca NewsClient (free with paper keys) for high-impact corporate catalysts."""
    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")
    if not (api_key and secret_key):
        return []
    from alpaca.data.historical.news import NewsClient
    from alpaca.data.requests import NewsRequest

    client = NewsClient(api_key, secret_key)
    start = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)
    batches: list[list[str] | None] = (
        [symbols[i : i + 25] for i in range(0, len(symbols), 25)] if symbols else [None]
    )
    hits: list[ScannedCatalyst] = []
    seen_ids: set[str] = set()
    with _open_jev_client() as jev_client:
        for batch in batches:
            req_kwargs: dict[str, Any] = {"start": start, "limit": limit, "sort": "desc"}
            if batch:
                req_kwargs["symbols"] = ",".join(batch)
            resp = client.get_news(NewsRequest(**req_kwargs))
            items = resp.data.get("news", []) if hasattr(resp, "data") else []
            for item in items:
                nid = str(getattr(item, "id", "") or getattr(item, "headline", ""))
                if nid in seen_ids:
                    continue
                seen_ids.add(nid)
                headline = str(getattr(item, "headline", "") or "")
                classified = classify_headline(headline, jev_client=jev_client)
                if classified is None:
                    continue
                archetype, direction = classified
                syms = tuple(sorted({s.upper() for s in (getattr(item, "symbols", None) or []) if s}))
                created = getattr(item, "created_at", None)
                ts = created.isoformat() if created is not None else ""
                url = str(getattr(item, "url", "") or "")
                summary = str(getattr(item, "summary", "") or "")[:140]
                hits.append(ScannedCatalyst("alpaca_news", ts, syms, archetype, direction, headline, url, summary))
    return hits


def _extract_tickers_from_display_names(names: list[Any]) -> tuple[str, ...]:
    tickers: list[str] = []
    for group in re.findall(r"\(([A-Z0-9,\-\s]+)\)", " ".join(str(n) for n in names)):
        if group.startswith("CIK"):
            continue
        for tok in group.split(","):
            t = tok.strip()
            if 1 <= len(t) <= 5 and t.isalpha() and t not in tickers:
                tickers.append(t)
    return tuple(tickers[:3])


def scan_edgar_filings(days: int = 3, limit: int = 20) -> list[ScannedCatalyst]:
    """Scan SEC EDGAR full-text search for recent SC 13D activist stakes and 8-K deal/termination filings."""
    import requests

    headers = {"User-Agent": os.getenv("SEC_USER_AGENT", SEC_USER_AGENT), "Accept": "application/json"}
    end = dt.date.today()
    start = end - dt.timedelta(days=days)
    queries = [
        ("SC 13D", "", "activist_13d", "long"),
        ("8-K", '"1.02" OR "merger agreement" OR "termination of a material"', "deal_break", "short_via_inverse"),
    ]
    hits: list[ScannedCatalyst] = []
    seen: set[tuple[str, str, str]] = set()
    for form, q, default_arch, default_dir in queries:
        params = {
            "q": q or "*",
            "forms": form,
            "dateRange": "custom",
            "startdt": start.isoformat(),
            "enddt": end.isoformat(),
            "from": "0",
            "size": str(limit),
        }
        resp = requests.get("https://efts.sec.gov/LATEST/search-index", params=params, headers=headers, timeout=15)
        resp.raise_for_status()
        for hit in resp.json().get("hits", {}).get("hits", []):
            src = hit.get("_source", {})
            names = src.get("display_names") or []
            label = str(names[0]) if names else form
            file_date = str(src.get("file_date") or "")
            cik = str((src.get("ciks") or [""])[0]).lstrip("0")
            dedupe_key = (form, cik or label, file_date)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            tickers = _extract_tickers_from_display_names(names)
            url = f"https://www.sec.gov/edgar/browse/?CIK={cik}" if cik else "https://www.sec.gov/edgar/search/"
            headline = f"SEC {form}: {label}"
            classified = _classify_headline_regex(headline)
            arch, direction = classified if classified else (default_arch, default_dir)
            hits.append(ScannedCatalyst("sec_edgar", file_date, tickers, arch, direction, headline, url, form))
    return hits


def scan_edgar_odd_lot_tenders(days: int = 7, limit: int = 20) -> list[ScannedCatalyst]:
    """Scan SEC EDGAR SC TO-I / SC TO-T filings mentioning odd-lot priority (<=99 shares)."""
    import requests

    headers = {"User-Agent": os.getenv("SEC_USER_AGENT", SEC_USER_AGENT), "Accept": "application/json"}
    end = dt.date.today()
    start = end - dt.timedelta(days=days)
    params = {
        "q": '"odd lot" OR "odd-lot"',
        "forms": "SC TO-I,SC TO-T",
        "dateRange": "custom",
        "startdt": start.isoformat(),
        "enddt": end.isoformat(),
        "from": "0",
        "size": str(limit),
    }
    resp = requests.get("https://efts.sec.gov/LATEST/search-index", params=params, headers=headers, timeout=15)
    resp.raise_for_status()
    hits: list[ScannedCatalyst] = []
    seen: set[tuple[str, str, str]] = set()
    for hit in resp.json().get("hits", {}).get("hits", []):
        src = hit.get("_source", {})
        form = str(src.get("form") or "SC TO-I")
        names = src.get("display_names") or []
        label = str(names[0]) if names else form
        file_date = str(src.get("file_date") or "")
        cik = str((src.get("ciks") or [""])[0]).lstrip("0")
        dedupe_key = (form, cik or label, file_date)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        tickers = _extract_tickers_from_display_names(names)
        url = f"https://www.sec.gov/edgar/browse/?CIK={cik}" if cik else "https://www.sec.gov/edgar/search/"
        hits.append(
            ScannedCatalyst(
                "sec_odd_lot",
                file_date,
                tickers,
                "odd_lot_tender",
                "long",
                f"SEC {form} odd-lot tender: {label}",
                url,
                "odd-lot priority (<=99 sh)",
            )
        )
    return hits


def scan_edgar_spinoffs(days: int = 14, limit: int = 20) -> list[ScannedCatalyst]:
    """Scan SEC EDGAR Form 10-12B / 10-12G spin-off registrations."""
    import requests

    headers = {"User-Agent": os.getenv("SEC_USER_AGENT", SEC_USER_AGENT), "Accept": "application/json"}
    end = dt.date.today()
    start = end - dt.timedelta(days=days)
    params = {
        "q": "*",
        "forms": "10-12B,10-12G",
        "dateRange": "custom",
        "startdt": start.isoformat(),
        "enddt": end.isoformat(),
        "from": "0",
        "size": str(limit),
    }
    resp = requests.get("https://efts.sec.gov/LATEST/search-index", params=params, headers=headers, timeout=15)
    resp.raise_for_status()
    hits: list[ScannedCatalyst] = []
    seen: set[tuple[str, str, str]] = set()
    for hit in resp.json().get("hits", {}).get("hits", []):
        src = hit.get("_source", {})
        form = str(src.get("form") or "10-12B")
        names = src.get("display_names") or []
        label = str(names[0]) if names else form
        file_date = str(src.get("file_date") or "")
        cik = str((src.get("ciks") or [""])[0]).lstrip("0")
        dedupe_key = (form, cik or label, file_date)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        tickers = _extract_tickers_from_display_names(names)
        url = f"https://www.sec.gov/edgar/browse/?CIK={cik}" if cik else "https://www.sec.gov/edgar/search/"
        hits.append(
            ScannedCatalyst(
                "sec_spinoff",
                file_date,
                tickers,
                "spinoff_form10",
                "long",
                f"SEC {form} spin-off: {label}",
                url,
                "forced-selling watch",
            )
        )
    return hits


def scan_polymarket(limit: int = 50, min_move: float = 0.05) -> list[ScannedCatalyst]:
    """Scan Polymarket public Gamma API for finance/M&A/macro markets with notable 24h odds shifts."""
    import requests

    resp = requests.get(
        "https://gamma-api.polymarket.com/markets",
        params={"active": "true", "closed": "false", "order": "volume24hr", "ascending": "false", "limit": str(limit)},
        timeout=15,
    )
    resp.raise_for_status()
    markets = resp.json()
    if not isinstance(markets, list):
        return []
    scored: list[tuple[float, ScannedCatalyst]] = []
    for m in markets:
        question = str(m.get("question") or "")
        if not _FINANCE_MARKET_RE.search(question):
            continue
        move = float(m.get("oneDayPriceChange") or 0.0)
        vol24 = float(m.get("volume24hr") or 0.0)
        if abs(move) < min_move and vol24 < 500_000:
            continue
        slug = str(m.get("slug") or "")
        url = f"https://polymarket.com/event/{slug}" if slug else "https://polymarket.com"
        direction = "long" if move >= 0 else "short_via_inverse"
        detail = f"24h odds move {move:+.1%}, 24h vol ${vol24:,.0f}"
        scored.append(
            (
                abs(move),
                ScannedCatalyst(
                    "polymarket",
                    str(m.get("updatedAt") or ""),
                    _infer_tickers(question),
                    "prediction_market_shift",
                    direction,
                    question,
                    url,
                    detail,
                ),
            )
        )
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored]


def scan_kalshi(limit: int = 40) -> list[ScannedCatalyst]:
    """Scan Kalshi public open markets for macro/corporate finance event pricing."""
    import requests

    resp = requests.get(
        "https://api.elections.kalshi.com/trade-api/v2/markets",
        params={"status": "open", "limit": str(limit)},
        timeout=15,
    )
    resp.raise_for_status()
    markets = resp.json().get("markets", [])
    hits: list[ScannedCatalyst] = []
    for m in markets:
        title = str(m.get("title") or "")
        if not _FINANCE_MARKET_RE.search(title):
            continue
        yes_bid = m.get("yes_bid")
        vol = m.get("volume_24h") or m.get("volume") or 0
        ticker = str(m.get("ticker") or "")
        detail = f"yes_bid={yes_bid}c vol={vol}"
        hits.append(
            ScannedCatalyst(
                "kalshi",
                str(m.get("open_time") or ""),
                (),
                "prediction_market_shift",
                "long",
                title,
                f"https://kalshi.com/markets/{ticker}" if ticker else "https://kalshi.com",
                detail,
            )
        )
    return hits


DEFAULT_SHORT_VOL_WATCHLIST: tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "NVDA", "TSLA", "AAPL", "MSFT", "AMD", "PLTR", "COIN", "MSTR",
)


def scan_edgar_form4(
    days: int = 2,
    *,
    max_filings: int = 300,
    min_dollars: float = 25_000.0,
    symbols: list[str] | None = None,
) -> list[ScannedCatalyst]:
    """Scan SEC EDGAR Form 4 filings for open-market insider cluster buys (code P)."""
    from trader.market_feeds import fetch_form4_insider_buys

    _, clusters = fetch_form4_insider_buys(
        days=days,
        max_filings=max_filings,
        min_dollars=min_dollars,
        symbols=symbols,
    )
    hits: list[ScannedCatalyst] = []
    for c in clusters:
        who = ", ".join(c.who)
        kind_tag = f"{c.insiders}-insider cluster" if c.insiders >= 2 else "large insider buy"
        headline = f"Form 4 {kind_tag}: {c.ticker} (${c.total_dollars:,.0f})"
        detail = f"{c.buys} buy(s) by {who}" if who else f"{c.buys} open-market buy(s)"
        hits.append(
            ScannedCatalyst(
                "sec_form4",
                c.latest_date,
                (c.ticker,),
                "insider_cluster",
                "long",
                headline,
                c.filing_url,
                detail,
            )
        )
    return hits


def scan_finra_short_volume(
    symbols: list[str] | None = None,
    *,
    window: int = 20,
    min_zscore: float = 2.0,
) -> list[ScannedCatalyst]:
    """Scan FINRA Reg SHO daily short-sale volume for z-score extremes vs trailing window."""
    from trader.market_feeds import fetch_finra_short_volume

    watchlist = (
        list(dict.fromkeys(s.upper().strip() for s in symbols if s.strip()))
        if symbols
        else list(DEFAULT_SHORT_VOL_WATCHLIST)
    )
    readings, _ = fetch_finra_short_volume(watchlist, window=window)
    hits: list[ScannedCatalyst] = []
    for r in readings:
        if r.zscore is None or abs(r.zscore) < min_zscore:
            continue
        if r.zscore >= min_zscore:
            direction = "short_via_inverse"
            headline = f"FINRA short-volume surge ({r.short_ratio_pct:.1f}%, z={r.zscore:+.1f}): {r.symbol}"
        else:
            direction = "long"
            headline = f"FINRA short-volume drop ({r.short_ratio_pct:.1f}%, z={r.zscore:+.1f}): {r.symbol}"
        avg_txt = f"{r.avg_ratio_pct:.1f}%" if r.avg_ratio_pct is not None else "n/a"
        vol_txt = f"{r.vol_vs_avg:.2f}x" if r.vol_vs_avg is not None else "n/a"
        detail = f"{window}d avg {avg_txt}, vol {vol_txt} ({r.total_vol:,} sh)"
        url = f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{r.date.replace('-', '')}.txt"
        hits.append(
            ScannedCatalyst(
                "finra_short_vol",
                r.date,
                (r.symbol,),
                "short_volume_spike",
                direction,
                headline,
                url,
                detail,
            )
        )
    return hits


def scan_edgar_13f(
    funds: list[str] | None = None,
    *,
    top: int = 10,
    min_funds: int = 3,
) -> list[ScannedCatalyst]:
    """Scan SEC EDGAR 13F-HR filings for multi-fund consensus adds and cuts."""
    from trader.market_feeds import fetch_13f_consensus

    report = fetch_13f_consensus(funds, top=top)
    period = max((p for _, p in report.funds_compared), default="")
    hits: list[ScannedCatalyst] = []
    for rows, direction, verb in (
        (report.most_added, "long", "consensus add"),
        (report.most_cut, "short_via_inverse", "consensus cut"),
    ):
        for r in rows:
            if int(r["funds"]) < min_funds:
                continue
            sym_tuple = _infer_tickers(str(r["name"]))
            headline = f"13F {verb} ({r['funds']} funds): {r['name']} ({r['cusip']})"
            detail = f"est ${abs(float(r['est_traded'])):,.0f} ({r['who']})"
            hits.append(
                ScannedCatalyst(
                    "sec_13f",
                    period,
                    sym_tuple,
                    "institutional_13f",
                    direction,
                    headline,
                    "https://www.sec.gov/edgar/searchedgar/companysearch",
                    detail,
                )
            )
    return hits


def scan_all_sources(
    symbols: list[str] | None = None,
    *,
    hours: int = 24,
    edgar_days: int = 3,
    include_polymarket: bool = True,
    include_kalshi: bool = True,
    include_form4: bool = True,
    form4_days: int = 2,
    form4_max_filings: int = 300,
    include_short_volume: bool = True,
    short_vol_min_z: float = 2.0,
    include_13f: bool = False,
    include_odd_lot: bool = True,
    odd_lot_days: int = 7,
    include_spinoffs: bool = True,
    spinoff_days: int = 14,
) -> tuple[list[ScannedCatalyst], list[str]]:
    """Run all free catalyst scanners; never crash if one upstream source is down."""
    results: list[ScannedCatalyst] = []
    warnings: list[str] = []
    scanners: list[tuple[str, Any]] = [
        ("alpaca_news", lambda: scan_alpaca_news(symbols, hours=hours)),
        ("sec_edgar", lambda: scan_edgar_filings(days=edgar_days)),
    ]
    if include_odd_lot:
        scanners.append(("sec_odd_lot", lambda: scan_edgar_odd_lot_tenders(days=odd_lot_days)))
    if include_spinoffs:
        scanners.append(("sec_spinoff", lambda: scan_edgar_spinoffs(days=spinoff_days)))
    if include_polymarket:
        scanners.append(("polymarket", scan_polymarket))
    if include_kalshi:
        scanners.append(("kalshi", scan_kalshi))
    if include_form4:
        scanners.append(
            ("sec_form4", lambda: scan_edgar_form4(days=form4_days, max_filings=form4_max_filings, symbols=symbols))
        )
    if include_short_volume:
        scanners.append(
            ("finra_short_vol", lambda: scan_finra_short_volume(symbols, min_zscore=short_vol_min_z))
        )
    if include_13f:
        scanners.append(("sec_13f", scan_edgar_13f))
    for name, fn in scanners:
        try:
            results.extend(fn())
        except Exception as error:
            warnings.append(f"{name}: {error}")
    return results, warnings


def render_scan_markdown(items: list[ScannedCatalyst], warnings: list[str], today: str) -> str:
    lines = [f"# Catalyst Scan {today}", ""]
    if warnings:
        lines.append("## Feed warnings")
        lines.extend(f"- {w}" for w in warnings)
        lines.append("")
    if not items:
        lines.append("No high-impact catalysts matched in this window.")
        return "\n".join(lines) + "\n"
    lines.append("| Source | Archetype | Dir | Symbols (Proxy) | Headline | Detail |")
    lines.append("|---|---|---|---|---|---|")
    for item in items:
        if item.symbols:
            sym_str = ", ".join(
                f"{s}->{suggest_instrument(s, item.direction)}" if item.direction == "short_via_inverse" else s
                for s in item.symbols[:4]
            )
        else:
            sym_str = "macro/multi"
        hl = item.headline.replace("|", "/").strip()
        if item.url:
            hl = f"[{hl}]({item.url})"
        lines.append(
            f"| {item.source_kind} | `{item.archetype}` | {item.direction} | {sym_str} | {hl} | {item.detail.replace('|', '/')} |"
        )
    return "\n".join(lines) + "\n"
