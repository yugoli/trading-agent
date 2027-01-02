"""Overfit gate: the last check between "backtest looks good" and PAPER.

Order matters. The holdout (most recent ~30%) is locked by date first, every other row sees only the
bars before it, and the holdout is opened once with frozen settings. Thresholds live in
`config/overfit_gate.json`; every holdout look is appended to `registry/holdout_burns.jsonl`.

Any REJECT row -> REJECT. Else any MARGINAL row -> SHADOW (log signals, no orders). Else PAPER-eligible.
The gate never deploys anything; the owner does.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import itertools
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trader.overfit_variants import FAMILIES, Family, Params, label
from trader.backtest import BacktestResult, run_backtest
from trader.strategy import REGISTRY
from trader.verifier import (
    VerifierError,
    _newey_west_std,
    cscv_pbo,
    daily_sharpe,
    deflated_sharpe,
    load_verifier_rules,
    monte_carlo_trade_dd,
)

GATE_RULES_PATH = Path("config/overfit_gate.json")
GATE_LEDGER = Path("registry/overfit_gate.jsonl")
GATE_OVERRIDES = Path("registry/gate_overrides.jsonl")
HOLDOUT_LOCKS = Path("registry/holdout_locks.json")
HOLDOUT_BURNS = Path("registry/holdout_burns.jsonl")

_POOL_CACHE: dict[tuple[Any, ...], pd.DataFrame] = {}  # basket matrices shared by sleeves of one strategy

PASS, MARGINAL, REJECT, INFO = "pass", "marginal", "reject", "info"


class GateError(VerifierError):
    pass


@dataclass(frozen=True)
class Row:
    name: str
    status: str
    detail: str


def load_gate_rules(path: Path = GATE_RULES_PATH) -> dict[str, Any]:
    if not path.exists():
        raise GateError(f"gate rules missing: {path}")
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **record}
    with path.open("a") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")


# --- holdout lock ----------------------------------------------------------------------------------

def lock_holdout(strategy: str, index: pd.DatetimeIndex, fraction: float, path: Path = HOLDOUT_LOCKS) -> str:
    """Return the strategy's locked holdout start date, fixing it on first call. It never moves afterwards."""
    locks = json.loads(path.read_text()) if path.exists() else {}
    if strategy not in locks:
        days = index.normalize().unique()
        locks[strategy] = {
            "holdout_start": str(days[int(len(days) * (1.0 - fraction))].date()),
            "locked_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(locks, indent=2) + "\n")
    return str(locks[strategy]["holdout_start"])


def _split(bars: pd.DataFrame, holdout_start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = pd.Timestamp(holdout_start, tz=bars.index.tz)
    dev = bars[bars.index < cutoff]
    dev.attrs.update(bars.attrs)
    return dev, bars[bars.index >= cutoff]


# --- statistics ------------------------------------------------------------------------------------

def variant_daily_returns(bars: pd.DataFrame, target: pd.Series, cost_bps: float) -> pd.Series:
    """Next-bar-open daily returns of a 0/1 target, costs charged on every change of position."""
    position = np.r_[0.0, target.to_numpy(dtype=float)[:-1]]
    opens, closes = bars["Open"].to_numpy(dtype=float), bars["Close"].to_numpy(dtype=float)
    move = np.r_[opens[1:] / opens[:-1] - 1.0, closes[-1] / opens[-1] - 1.0]
    turnover = np.abs(np.diff(position, prepend=0.0))
    turnover[-1] += position[-1]
    growth = pd.Series(1.0 + position * move - turnover * cost_bps / 10_000.0, index=bars.index)
    return growth.groupby(bars.index.normalize()).prod() - 1.0


def entry_days(target: pd.Series) -> pd.DatetimeIndex:
    """Distinct sessions on which the target turns on (signal date)."""
    on = (target > 0) & (target.shift(1, fill_value=0.0) == 0)
    return target.index[on].normalize().unique()


def event_blocks(days: pd.DatetimeIndex, events: pd.DatetimeIndex, n_blocks: int, min_events: int) -> np.ndarray | None:
    """Label each day 0..n_blocks-1 so every block holds the same number of trade events.

    Cuts sit midway between neighbouring events so no trade is split. None when there are too few events.
    """
    events = events.sort_values()
    if len(events) < n_blocks * min_events:
        return None
    firsts = [int(round(k * len(events) / n_blocks)) for k in range(1, n_blocks)]
    cuts = pd.DatetimeIndex([events[i - 1] + (events[i] - events[i - 1]) / 2 for i in firsts])
    return np.asarray(cuts.searchsorted(days, side="left"))


def block_pbo(matrix: pd.DataFrame, blocks: np.ndarray, n_blocks: int) -> tuple[float, int]:
    """CSCV PBO for blocks of unequal length. Returns (pbo, number of half/half splits)."""
    values = matrix.to_numpy(dtype=float)
    member = np.eye(n_blocks)[blocks]  # T x S
    count, total, square = member.sum(0), member.T @ values, member.T @ (values * values)

    def sharpe(mask: np.ndarray) -> np.ndarray:
        n = (mask @ count)[:, None]
        mean = (mask @ total) / n
        sd = np.sqrt(np.maximum((mask @ square) / n - mean * mean, 0.0))
        return np.divide(mean, sd, out=np.zeros_like(mean), where=sd > 1e-12)

    combos = list(itertools.combinations(range(n_blocks), n_blocks // 2))
    mask = np.zeros((len(combos), n_blocks))
    for i, combo in enumerate(combos):
        mask[i, list(combo)] = 1.0
    train, test = sharpe(mask), sharpe(1.0 - mask)
    picked = test[np.arange(len(combos)), train.argmax(1)][:, None]
    rank = (test < picked - 1e-12).sum(1) + 0.5 * ((np.abs(test - picked) <= 1e-12).sum(1) + 1.0)
    return float(np.mean(rank / (values.shape[1] + 1.0) <= 0.5)), len(combos)


def reality_check(
    matrix: pd.DataFrame, chosen: str, *, draws: int, block_min: int, block_max: int, seed: int = 42
) -> float:
    """Share of block-bootstrap redraws whose best zero-edge variant scores below the CHOSEN variant.

    White's Reality Check with studentized means. Every redraw resamples the same days for all variants
    (blocks of block_min..block_max days) after removing each variant's own mean, so the best of each
    redraw is pure luck. Tests the variant we would trade, not the best one in the matrix.
    """
    values = matrix.to_numpy(dtype=float)
    t, _ = values.shape
    scale = _newey_west_std(values, max_lag=block_max)
    live = scale > 1e-12
    col = matrix.columns.get_loc(chosen)
    if not live[col]:
        return 0.0
    weight = np.where(live, math.sqrt(t) / np.where(live, scale, 1.0), 0.0)
    observed = float(values[:, col].mean() * weight[col])
    centered = values - values.mean(0)
    rng = np.random.default_rng(seed)
    below = 0
    for _ in range(draws):
        lengths = rng.integers(block_min, block_max + 1, size=t // block_min + 1)
        lengths = lengths[: int(np.searchsorted(np.cumsum(lengths), t)) + 1]
        starts = rng.integers(0, t, size=len(lengths))
        idx = (np.repeat(starts, lengths) + np.concatenate([np.arange(n) for n in lengths]))[:t] % t
        below += float((centered[idx].mean(0) * weight).max()) < observed
    return below / draws


def sharpe_ann(daily: pd.Series) -> float:
    return (daily_sharpe(daily) or 0.0) * math.sqrt(252.0)


def worst_dsr(daily: pd.Series, matrix: pd.DataFrame, ladder: Sequence[int]) -> dict[int, float]:
    """DSR at each trial count, with the spread of variant Sharpes floored at its no-skill value 1/T."""
    spread = float(np.var([daily_sharpe(matrix[c]) or 0.0 for c in matrix]))
    variance = max(spread, 1.0 / max(len(daily), 2))
    return {int(n): round(deflated_sharpe(daily, int(n), variance), 4) for n in ladder}


# --- holdout ---------------------------------------------------------------------------------------

def fingerprint(family: Family, chosen: Params, cost_bps: float) -> str:
    source = inspect.getsource(family.targets) + inspect.getsource(REGISTRY[family.strategy].fn)
    return hashlib.sha256(f"{label(chosen)}|{cost_bps}|{source}".encode()).hexdigest()[:12]


def _holdout_row(
    family: Family, symbol: str, chosen: Params, run: Callable[[], BacktestResult], holdout_start: str,
    cost_bps: float, burns_path: Path,
) -> tuple[Row, dict[str, Any] | None]:
    """Open the holdout once. Re-running identical settings replays the stored look; changed settings are refused."""
    rules = load_verifier_rules()["holdout"]
    fp = fingerprint(family, chosen, cost_bps)
    burns = [b for b in read_jsonl(burns_path) if b["strategy"] == family.strategy]
    gate_looks = [b for b in burns if b.get("source") == "gate" and b["holdout_start"] == holdout_start]
    same = next((b for b in gate_looks if b["fingerprint"] == fp and b["symbol"] == symbol), None)
    if same is None and any(b["fingerprint"] != fp for b in gate_looks):
        return Row("holdout", REJECT, "spent on other settings; a new holdout is needed"), None
    if same is not None:
        metrics = same["metrics"]
    else:
        res = run()
        looks = len(gate_looks) + 1
        metrics = {
            "start": str(res.start.date()), "end": str(res.end.date()), "trades": res.trades,
            "return_pct": round(res.return_pct, 2), "buy_hold_pct": round(res.buy_hold_pct, 2),
            "sharpe": round(sharpe_ann(res.daily_returns), 2), "profit_factor": round(res.profit_factor, 2),
            "worst_day_pct": round(res.worst_day_pct, 2), "max_dd_pct": round(res.max_drawdown_pct, 2),
            "dsr": round(deflated_sharpe(res.daily_returns, looks), 3), "looks": looks,
        }
        append_jsonl(burns_path, {
            "source": "gate", "strategy": family.strategy, "symbol": symbol, "holdout_start": holdout_start,
            "params": label(chosen), "fingerprint": fp, "cost_bps": cost_bps, "metrics": metrics,
        })
    fails = [
        text for bad, text in (
            (metrics["return_pct"] <= 0, "return <= 0"),
            (metrics["trades"] < rules["min_trades"], f"trades < {rules['min_trades']}"),
            (metrics["sharpe"] < rules["min_sharpe"], f"Sharpe < {rules['min_sharpe']}"),
            (metrics["profit_factor"] < rules["min_profit_factor"], f"PF < {rules['min_profit_factor']}"),
            (metrics["dsr"] < rules["min_deflated_sharpe"], f"DSR < {rules['min_deflated_sharpe']}"),
            (metrics["worst_day_pct"] < rules["worst_day_pct"], f"worst day < {rules['worst_day_pct']}%"),
        ) if bad
    ]
    earlier = sum(1 for b in burns if b.get("source") != "gate" and b.get("symbol") in (symbol, "*"))
    text = (
        f"{metrics['start']}..{metrics['end']}: ret {metrics['return_pct']:+.1f}% (b&h {metrics['buy_hold_pct']:+.1f}%), "
        f"Sharpe {metrics['sharpe']:.2f}, PF {metrics['profit_factor']:.2f}, {metrics['trades']} trades, DSR {metrics['dsr']:.3f}"
    )
    if fails:
        return Row("holdout", REJECT, f"{text}; fails: {', '.join(fails)}"), metrics
    if earlier:
        return Row("holdout", MARGINAL, f"{text}; window already seen {earlier}x before this gate"), metrics
    return Row("holdout", PASS, text), metrics


# --- the gate --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class GateReport:
    strategy: str
    symbol: str
    params: str
    verdict: str  # PAPER | SHADOW | REJECT
    rows: tuple[Row, ...]
    record: dict[str, Any]


def verdict_of(rows: Sequence[Row]) -> str:
    states = {r.status for r in rows}
    return "REJECT" if REJECT in states else ("SHADOW" if MARGINAL in states else "PAPER")


def _tier(value: float, pass_below: float, reject_above: float) -> str:
    return PASS if value < pass_below else (REJECT if value > reject_above else MARGINAL)


def run_gate(
    strategy: str,
    symbol: str,
    load: Callable[[str, str], pd.DataFrame],
    *,
    chosen: Params | None = None,
    cost_bps: float | None = None,
    open_holdout: str = "if-clean",  # "if-clean" | "always" | "never"
    registry: Path = Path("registry"),
    rules: dict[str, Any] | None = None,
) -> GateReport:
    if strategy not in FAMILIES:
        raise GateError(f"{strategy}: no parameter neighbourhood in overfit_variants.FAMILIES; add one before gating")
    if open_holdout not in ("if-clean", "always", "never"):
        raise GateError(f"unknown open_holdout {open_holdout!r}")
    rules = rules or load_gate_rules()
    family = FAMILIES[strategy]
    chosen = {**family.chosen, **(chosen or {})}
    cost = family.cost_bps if cost_bps is None else cost_bps
    variants = family.variants()
    if chosen not in variants:
        raise GateError(f"{label(chosen)} is not in the variant matrix")
    name = label(chosen)
    symbol = symbol.upper()

    bars = load(symbol, family.timeframe)
    start = family.history_start
    if start:
        bars = bars[bars.index >= pd.Timestamp(start, tz=bars.index.tz)]
        bars.attrs["symbol"] = symbol
    holdout_start = lock_holdout(strategy, bars.index, rules["holdout_fraction"], registry / HOLDOUT_LOCKS.name)
    dev, _ = _split(bars, holdout_start)

    def matrix_for(frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            label(v): variant_daily_returns(frame, family.targets(frame, **v), cost) for v in variants
        })

    own = matrix_for(dev)
    target = family.targets(dev, **chosen)
    res = run_backtest(REGISTRY[strategy], dev, cost_bps=cost, target=target)
    daily = own[name]
    years = max((dev.index[-1] - dev.index[0]).days / 365.25, 1e-9)
    per_year = res.trades / years
    rows = [
        Row(
            "frequency", PASS if per_year >= rules["min_trades_per_year"] else REJECT,
            f"{per_year:.1f} trades/yr ({res.trades} in dev {dev.index[0].date()}..{dev.index[-1].date()}, "
            f"{len(entry_days(target))} entry days)",
        )
    ]
    record: dict[str, Any] = {
        "strategy": strategy, "symbol": symbol, "params": name, "cost_bps": cost, "holdout_start": holdout_start,
        "dev_trades": res.trades, "trades_per_year": round(per_year, 1), "dev_return_pct": round(res.return_pct, 1),
        "dev_buy_hold_pct": round(res.buy_hold_pct, 1), "dev_sharpe": round(sharpe_ann(daily), 2),
        "dev_profit_factor": round(res.profit_factor, 2), "n_variants": len(variants),
    }

    # PBO: even daily blocks, or equal-trade-count blocks on the pooled basket for low-frequency rules.
    cfg = rules["pbo"]
    if per_year >= cfg["low_freq_trades_per_year"]:
        pbo, basis = cscv_pbo(own, n_blocks=cfg["blocks"]).pbo, f"{symbol}, daily blocks, {res.trades} trades"
        record["effective_n"] = res.trades
    else:
        members = {}
        target_by_symbol = {}
        for sym in family.universe:
            frame = dev if sym == symbol else load(sym, family.timeframe)
            if start:
                frame = frame[frame.index >= pd.Timestamp(start, tz=frame.index.tz)]
            frame.attrs["symbol"] = sym
            frame, _ = _split(frame, holdout_start)
            if len(frame) < 252:
                continue
            key = (strategy, sym, cost, holdout_start, id(load))
            if key not in _POOL_CACHE:
                _POOL_CACHE[key] = matrix_for(frame)
            members[sym] = _POOL_CACHE[key]
            target_by_symbol[sym] = family.targets(frame, **chosen)
        pooled = sum(m.reindex(own.index).fillna(0.0) for m in members.values()) / len(members)
        events = pd.DatetimeIndex(sorted({d for t in target_by_symbol.values() for d in entry_days(t)}))
        raw = sum(len(entry_days(t)) for t in target_by_symbol.values())
        corr = pd.DataFrame({s: m[name] for s, m in members.items()}).corr().to_numpy()
        k = len(members)
        rho = float(np.nanmean(corr[~np.eye(k, dtype=bool)])) if k > 1 else 1.0
        effective = raw / (1.0 + (k - 1) * max(rho, 0.0))
        record.update(pool_trades=raw, pool_entry_days=len(events), pool_symbols=k, pool_rho=round(rho, 2),
                      effective_n=round(effective), pool_dev_sharpe=round(sharpe_ann(pooled[name]), 2))
        blocks = event_blocks(pooled.index, events, cfg["blocks"], cfg["min_events_per_block"])
        pbo = None if blocks is None else block_pbo(pooled, blocks, cfg["blocks"])[0]
        basis = (f"{k}-symbol basket, trade-count blocks, {raw} trades on {len(events)} entry days, "
                 f"rho {rho:.2f}, effective n {effective:.0f}")
        own_blocks = event_blocks(own.index, entry_days(target), cfg["blocks"], cfg["min_events_per_block"])
        record["pbo_own_symbol"] = None if own_blocks is None else round(block_pbo(own, own_blocks, cfg["blocks"])[0], 4)
    record["pbo"] = None if pbo is None else round(pbo, 4)
    rows.append(
        Row("pbo", MARGINAL, f"not computable: {basis}") if pbo is None
        else Row("pbo", _tier(pbo, cfg["pass_below"], cfg["reject_above"]), f"{pbo:.1%} ({basis})")
    )

    rc = rules["reality_check"]
    beats = reality_check(own, name, draws=rc["draws"], block_min=rc["block_min"], block_max=rc["block_max"])
    record["reality_check_beats"] = beats
    rows.append(Row("reality_check", PASS if beats >= rc["min_beats"] else REJECT,
                    f"beats {beats:.1%} of best-of-{len(variants)} luck draws"))

    # Trials before 2026-12-29 were never logged per variant, so the true N is unknowable: use the worst rung.
    dsr = worst_dsr(daily, own, rules["trial_ladder"])
    worst = min(dsr.values())
    record["dsr"] = {str(k): v for k, v in dsr.items()}
    rows.append(Row("dsr", PASS if worst >= rules["min_dsr"] else REJECT,
                    " / ".join(f"N={n}: {v:.3f}" for n, v in dsr.items())))

    mc = monte_carlo_trade_dd(res.trade_returns, n_sims=rules["monte_carlo"]["draws"])
    budget = rules["monte_carlo"]["dd_budget_pct"]
    cap = min(1.0, budget / mc.p95_dd_pct) if mc.p95_dd_pct > 0 else 0.0
    record.update(mc_dd_median=mc.median_dd_pct, mc_dd_p95=mc.p95_dd_pct, max_size=round(cap, 2))
    rows.append(Row("mc_drawdown", INFO,
                    f"median {mc.median_dd_pct:.1f}%, worst-5% {mc.p95_dd_pct:.1f}%; max size {cap:.0%} for a {budget:g}% budget"))

    base = sharpe_ann(daily)
    around = {label(v): sharpe_ann(own[label(v)]) for v in family.neighbours(chosen)}
    low = min(around, key=around.get)
    if base <= 0 or around[low] <= 0:
        flat = REJECT
    else:
        flat = PASS if around[low] >= rules["plateau"]["marginal_ratio"] * base else MARGINAL
    record["plateau"] = {"chosen": round(base, 2), "min": round(around[low], 2), "max": round(max(around.values()), 2), "worst": low}
    rows.append(Row("plateau", flat, f"Sharpe {base:.2f}; neighbours {around[low]:.2f}..{max(around.values()):.2f} (worst {low})"))

    dev_clean = all(r.status != REJECT for r in rows)
    if open_holdout == "always" or (open_holdout == "if-clean" and dev_clean):
        def run_once() -> BacktestResult:
            hold = bars[bars.index >= pd.Timestamp(holdout_start, tz=bars.index.tz)]
            full = family.targets(bars, **chosen)
            return run_backtest(REGISTRY[strategy], hold, cost_bps=cost, target=full.loc[hold.index])

        row, metrics = _holdout_row(family, symbol, chosen, run_once, holdout_start, cost, registry / HOLDOUT_BURNS.name)
        record["holdout"] = metrics
    else:
        row = Row("holdout", INFO if not dev_clean else MARGINAL, "not opened")
    rows.append(row)

    verdict = verdict_of(rows)
    record.update(verdict=verdict, fingerprint=fingerprint(family, chosen, cost),
                  rows={r.name: [r.status, r.detail] for r in rows})
    append_jsonl(registry / GATE_LEDGER.name, record)
    return GateReport(strategy, symbol, name, verdict, tuple(rows), record)


def render_gate(report: GateReport) -> str:
    lines = [f"{report.strategy} / {report.symbol} [{report.params}] -> {report.verdict}"]
    lines += [f"  {r.name:<14}{r.status.upper():<9}{r.detail}" for r in report.rows]
    return "\n".join(lines)


# --- retroactive run -------------------------------------------------------------------------------

BARS_DIR = Path("data/cache/gate_bars")
AUDIT_BARS_DIR = Path("data/cache/audit_bars")

# Looks at holdout-period results that predate this gate, from ideas.json notes, registry/trials.jsonl and
# reports/overfit_audit/audit_report.md. "*" = every symbol the idea was screened on.
PRIOR_LOOKS: tuple[dict[str, str], ...] = (
    {"strategy": "orb", "symbol": "TSLA", "source": "overfit audit 2026-12-25, holdout 2025-01-01..2026-12-24"},
    {"strategy": "turn_of_month", "symbol": "*", "source": "compare 2026-12-03, 2500d 70/30 on @core"},
    {"strategy": "turn_of_month", "symbol": "DIA", "source": "overfit audit 2026-12-25, holdout 2025-01-01..2026-12-24"},
    {"strategy": "turn_of_month", "symbol": "XLV", "source": "overfit audit 2026-12-25, holdout 2025-01-01..2026-12-24"},
    {"strategy": "bond_month_end", "symbol": "*", "source": "verify --check-holdout on NVG 2026-12-29, 2026-06-01..2026-12-28"},
    {"strategy": "macro_ibs_daily", "symbol": "*", "source": "compare 2026-12-14, 2500d 70/30 on @macro+@core"},
    {"strategy": "macro_ibs_daily", "symbol": "XLI", "source": "overfit audit 2026-12-25"},
    {"strategy": "macro_ibs_daily", "symbol": "TLT", "source": "overfit audit 2026-12-25"},
    {"strategy": "nagel_sector_reversal", "symbol": "*", "source": "compare 2026-12-14, 2500d 70/30 on @sectors+@core"},
    {"strategy": "nagel_sector_reversal", "symbol": "QQQ", "source": "overfit audit 2026-12-25"},
    {"strategy": "stockbond_corr_trend", "symbol": "*", "source": "compare 2026-12-14, 2500d 70/30 on @core"},
    {"strategy": "stockbond_corr_trend", "symbol": "SMH", "source": "overfit audit 2026-12-25"},
)

RETRO: tuple[tuple[str, str, Params], ...] = (
    ("orb", "TSLA", {}),
    ("orb", "TSLA", {"floor_min": 30}),  # 10:00 ET entry floor
    *(("bond_month_end", s, {}) for s in ("PDI", "PTY", "NAD", "NEA")),
    *(("turn_of_month", s, {}) for s in ("DIA", "XLV")),
    *(("macro_ibs_daily", s, {}) for s in ("IWM", "EEM", "XLI", "XLV", "TLT", "UNG", "XLF")),
    ("nagel_sector_reversal", "QQQ", {}),
    ("stockbond_corr_trend", "SMH", {}),
)


def seed_prior_looks(path: Path = HOLDOUT_BURNS) -> None:
    """Log the looks made before the gate existed, once."""
    known = {(b["strategy"], b["symbol"], b["source"]) for b in read_jsonl(path)}
    for look in PRIOR_LOOKS:
        if (look["strategy"], look["symbol"], look["source"]) not in known:
            append_jsonl(path, look)


def gate_bars(symbol: str, timeframe: str, refresh: bool = False) -> pd.DataFrame:
    """Frozen bar snapshot so reruns are reproducible: Yahoo consolidated daily, cached SIP 5m, else the live source."""
    from trader.data import YAHOO_MAX_DAYS, load_bars

    path = BARS_DIR / f"{symbol}_{timeframe}.pkl.gz"
    if path.exists() and not refresh:
        bars = pd.read_pickle(path)
    else:
        cached = sorted(AUDIT_BARS_DIR.glob(f"{symbol}_{timeframe}_*.pkl.gz"))
        if timeframe != "1d" and cached:
            bars = pd.read_pickle(cached[-1])
        elif timeframe == "1d":
            bars = load_bars(symbol, "1d", YAHOO_MAX_DAYS["1d"], "yahoo")
        else:
            bars = load_bars(symbol, timeframe, 2500, "alpaca")
        path.parent.mkdir(parents=True, exist_ok=True)
        bars.to_pickle(path)
    bars = bars.copy()
    bars.attrs["symbol"] = symbol
    return bars


# --- deploy eligibility ----------------------------------------------------------------------------

def required_cost_bps(mid_slippage: Sequence[float], assumed_bps: float, ratio: float, min_fills: int) -> float:
    """Cost a new approval must be tested at: the live average once it runs more than 50% over the assumption."""
    clean = [float(x) for x in mid_slippage if x is not None and math.isfinite(float(x))]
    if len(clean) < min_fills:
        return assumed_bps
    mean = float(np.mean(clean))
    return mean if mean > ratio * assumed_bps else assumed_bps


def eligibility(
    strategy: str, symbol: str, mid_slippage: Sequence[float] = (), *,
    ledger: Path = GATE_LEDGER, rules: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Is the latest gate record for the deployed settings PAPER, at a cost that matches live slippage?"""
    if strategy not in FAMILIES:
        return False, f"{strategy} has never been through the overfit gate"
    family = FAMILIES[strategy]
    settings = label(family.chosen)
    runs = [r for r in read_jsonl(ledger)
            if r["strategy"] == strategy and r["symbol"] == symbol.upper() and r["params"] == settings]
    if not runs:
        return False, f"no overfit-gate record for {strategy}/{symbol.upper()}; run: trader gate run {strategy} {symbol.upper()}"
    last = runs[-1]
    if last["fingerprint"] != fingerprint(family, family.chosen, last["cost_bps"]):
        return False, "strategy code changed since its last gate run"
    if last["verdict"] != "PAPER":
        return False, f"last gate verdict is {last['verdict']}"
    breach = (rules or load_gate_rules())["cost_breach"]
    needed = required_cost_bps(mid_slippage, family.cost_bps, breach["ratio"], breach["min_fills"])
    if last["cost_bps"] < needed:
        return False, f"live slippage averages {needed:.1f} bps; rerun the gate with --cost-bps {math.ceil(needed)}"
    return True, "gate verdict PAPER"


def require_gate(strategy: str, symbol: str, override: str = "", root: Path = Path(".")) -> str:
    """Raise unless the sleeve is PAPER-eligible or the owner gave a written override. Returns the reason."""
    from trader.journal import JOURNAL_FILE, Journal

    journal = root / JOURNAL_FILE
    slips = [r.slip_vs_mid_bps for r in Journal(journal).slippage_records(strategy=strategy)] if journal.exists() else []
    ok, reason = eligibility(strategy, symbol, slips, ledger=root / GATE_LEDGER)
    if ok:
        return reason
    if not override.strip():
        raise GateError(f"{strategy}/{symbol.upper()} blocked by overfit gate: {reason}")
    append_jsonl(root / GATE_OVERRIDES, {"strategy": strategy, "symbol": symbol.upper(), "blocked_by": reason, "owner_reason": override.strip()})
    return f"owner override ({override.strip()}): {reason}"
