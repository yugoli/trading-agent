"""Scheduled catalyst post-mortems and empirical archetype base rates.

Closes the Track B feedback loop: every closed, expired, or past-expiry catalyst gets a
graded post-mortem appended to `registry/catalyst_postmortems.jsonl`. Paper-traded setups
use actual fills from `journal.db`; unapproved/expired setups get a causal counterfactual
daily-bar simulation with conservative stop-before-target tie-breaking. Accumulated hit
rates and average returns by `archetype` inform future sizing.
"""

from __future__ import annotations

import datetime as dt
import json
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from trader.catalysts import MAX_TACTICAL_SIZE, Catalyst
from trader.slippage import SlippageRecord

POSTMORTEMS_FILE = Path("registry/catalyst_postmortems.jsonl")
DEFAULT_TACTICAL_SIZE = 0.10


@dataclass(frozen=True)
class CatalystPostmortem:
    catalyst_id: str
    graded_at: str
    created: str
    expires: str
    symbol: str
    instrument: str
    direction: str
    archetype: str
    catalyst_status: str
    traded: bool
    triggered: bool
    entry_date: str | None
    entry_price: float | None
    exit_date: str | None
    exit_price: float | None
    return_pct: float | None
    mfe_pct: float | None
    mae_pct: float | None
    outcome: str  # hit_target | hit_stop | expired_profit | expired_loss | never_triggered | no_data
    thesis_correct: bool | None
    note: str = ""


@dataclass(frozen=True)
class ArchetypeStats:
    archetype: str
    count: int
    traded: int
    wins: int
    hit_rate_pct: float
    target_rate_pct: float
    stop_rate_pct: float
    avg_return_pct: float
    median_return_pct: float
    avg_mfe_pct: float
    avg_mae_pct: float
    suggested_size: float


def load_postmortems(path: Path = POSTMORTEMS_FILE) -> tuple[CatalystPostmortem, ...]:
    if not path.exists():
        return ()
    rows: list[CatalystPostmortem] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
            rows.append(CatalystPostmortem(**raw))
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return tuple(rows)


def latest_postmortems(items: Sequence[CatalystPostmortem]) -> dict[str, CatalystPostmortem]:
    """Keep the most recent post-mortem per `catalyst_id`."""
    latest: dict[str, CatalystPostmortem] = {}
    for pm in items:
        latest[pm.catalyst_id] = pm
    return latest


def append_postmortem(pm: CatalystPostmortem, path: Path = POSTMORTEMS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(asdict(pm), default=str) + "\n")


def _window_bars(bars_1d: pd.DataFrame | None, start_date: str, end_date: str) -> pd.DataFrame:
    if bars_1d is None or bars_1d.empty:
        return pd.DataFrame()
    start_d = dt.date.fromisoformat(start_date)
    end_d = dt.date.fromisoformat(end_date)
    dates = bars_1d.index.date
    mask = [(start_d <= d <= end_d) for d in dates]
    return bars_1d.loc[mask].sort_index()


def _weighted_avg_price(fills: Sequence[SlippageRecord]) -> float | None:
    num = 0.0
    den = 0.0
    for f in fills:
        if f.fill_price is None or f.fill_price <= 0:
            continue
        qty = float(f.filled_qty) if f.filled_qty is not None and f.filled_qty > 0 else 1.0
        num += float(f.fill_price) * qty
        den += qty
    return (num / den) if den > 0 else None


def _fill_date(fill: SlippageRecord) -> str:
    raw = fill.fill_ts or fill.ts or ""
    return raw[:10] if len(raw) >= 10 else raw


def evaluate_catalyst_postmortem(
    catalyst: Catalyst,
    bars_1d: pd.DataFrame | None,
    *,
    journal_fills: Sequence[SlippageRecord] = (),
    graded_at: str | None = None,
) -> CatalystPostmortem:
    """Grade one catalyst using realized paper fills if available, else counterfactual daily bars."""
    stamp = graded_at or dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    buys = [f for f in journal_fills if f.side.lower() == "buy" and f.fill_price is not None and f.fill_price > 0]
    sells = [f for f in journal_fills if f.side.lower() == "sell" and f.fill_price is not None and f.fill_price > 0]
    if buys and sells:
        entry_px = _weighted_avg_price(buys)
        exit_px = _weighted_avg_price(sells)
        if entry_px is not None and exit_px is not None and entry_px > 0:
            entry_d = _fill_date(buys[0])
            exit_d = _fill_date(sells[-1])
            ret_pct = (exit_px / entry_px - 1.0) * 100.0
            mfe_pct: float | None = None
            mae_pct: float | None = None
            if entry_d and exit_d:
                w = _window_bars(bars_1d, entry_d, exit_d)
                if not w.empty:
                    mfe_pct = round((float(w["High"].max()) / entry_px - 1.0) * 100.0, 2)
                    mae_pct = round((float(w["Low"].min()) / entry_px - 1.0) * 100.0, 2)
            if ret_pct >= catalyst.target_pct * 0.95:
                outcome = "hit_target"
            elif ret_pct <= -catalyst.stop_pct * 0.95:
                outcome = "hit_stop"
            elif ret_pct > 0:
                outcome = "expired_profit"
            else:
                outcome = "expired_loss"
            return CatalystPostmortem(
                catalyst_id=catalyst.id,
                graded_at=stamp,
                created=catalyst.created,
                expires=catalyst.expires,
                symbol=catalyst.symbol,
                instrument=catalyst.instrument,
                direction=catalyst.direction,
                archetype=catalyst.archetype,
                catalyst_status=catalyst.status,
                traded=True,
                triggered=True,
                entry_date=entry_d or None,
                entry_price=round(entry_px, 2),
                exit_date=exit_d or None,
                exit_price=round(exit_px, 2),
                return_pct=round(ret_pct, 2),
                mfe_pct=mfe_pct,
                mae_pct=mae_pct,
                outcome=outcome,
                thesis_correct=ret_pct > 0,
                note=catalyst.note,
            )

    w = _window_bars(bars_1d, catalyst.created, catalyst.expires)
    if len(w) < 2:
        return CatalystPostmortem(
            catalyst_id=catalyst.id,
            graded_at=stamp,
            created=catalyst.created,
            expires=catalyst.expires,
            symbol=catalyst.symbol,
            instrument=catalyst.instrument,
            direction=catalyst.direction,
            archetype=catalyst.archetype,
            catalyst_status=catalyst.status,
            traded=False,
            triggered=False,
            entry_date=None,
            entry_price=None,
            exit_date=None,
            exit_price=None,
            return_pct=None,
            mfe_pct=None,
            mae_pct=None,
            outcome="no_data",
            thesis_correct=None,
            note="insufficient daily bars in catalyst window",
        )

    # Causal counterfactual: enter at next session open after creation bar.
    entry_bar = w.iloc[1]
    entry_px = float(entry_bar["Open"])
    entry_d = str(w.index[1].date())
    stop_px = entry_px * (1.0 - catalyst.stop_pct / 100.0)
    target_px = entry_px * (1.0 + catalyst.target_pct / 100.0)

    max_high = float(entry_bar["High"])
    min_low = float(entry_bar["Low"])
    exit_px = float(w["Close"].iloc[-1])
    exit_d = str(w.index[-1].date())
    ret_pct = (exit_px / entry_px - 1.0) * 100.0
    outcome = "expired_profit" if ret_pct > 0 else "expired_loss"

    for ts, row in w.iloc[1:].iterrows():
        hi = float(row["High"])
        lo = float(row["Low"])
        if hi > max_high:
            max_high = hi
        if lo < min_low:
            min_low = lo
        # Conservative tie-break: check stop before target on same-day breach.
        if lo <= stop_px:
            exit_px = stop_px
            exit_d = str(ts.date())
            ret_pct = -catalyst.stop_pct
            outcome = "hit_stop"
            break
        if hi >= target_px:
            exit_px = target_px
            exit_d = str(ts.date())
            ret_pct = catalyst.target_pct
            outcome = "hit_target"
            break

    mfe_pct = round((max_high / entry_px - 1.0) * 100.0, 2)
    mae_pct = round((min_low / entry_px - 1.0) * 100.0, 2)
    return CatalystPostmortem(
        catalyst_id=catalyst.id,
        graded_at=stamp,
        created=catalyst.created,
        expires=catalyst.expires,
        symbol=catalyst.symbol,
        instrument=catalyst.instrument,
        direction=catalyst.direction,
        archetype=catalyst.archetype,
        catalyst_status=catalyst.status,
        traded=False,
        triggered=True,
        entry_date=entry_d,
        entry_price=round(entry_px, 2),
        exit_date=exit_d,
        exit_price=round(exit_px, 2),
        return_pct=round(ret_pct, 2),
        mfe_pct=mfe_pct,
        mae_pct=mae_pct,
        outcome=outcome,
        thesis_correct=ret_pct > 0,
        note="counterfactual next-open simulation",
    )


def _suggest_size(count: int, hit_rate_pct: float, avg_return_pct: float) -> float:
    if count < 5:
        return DEFAULT_TACTICAL_SIZE
    if avg_return_pct <= 0.0 or hit_rate_pct < 40.0:
        return 0.05
    if hit_rate_pct >= 55.0 and avg_return_pct >= 1.5:
        return min(0.15, MAX_TACTICAL_SIZE)
    return DEFAULT_TACTICAL_SIZE


def archetype_stats(postmortems: Sequence[CatalystPostmortem]) -> list[ArchetypeStats]:
    """Aggregate deduplicated post-mortem outcomes into empirical base rates per archetype."""
    grouped: dict[str, list[CatalystPostmortem]] = defaultdict(list)
    for pm in latest_postmortems(postmortems).values():
        if pm.outcome == "no_data" or pm.return_pct is None:
            continue
        grouped[pm.archetype].append(pm)

    out: list[ArchetypeStats] = []
    for arch, rows in grouped.items():
        n = len(rows)
        rets = [float(r.return_pct) for r in rows if r.return_pct is not None]
        mfes = [float(r.mfe_pct) for r in rows if r.mfe_pct is not None]
        maes = [float(r.mae_pct) for r in rows if r.mae_pct is not None]
        wins = sum(1 for r in rets if r > 0)
        targets = sum(1 for r in rows if r.outcome == "hit_target")
        stops = sum(1 for r in rows if r.outcome == "hit_stop")
        traded = sum(1 for r in rows if r.traded)
        hit_rate = round(100.0 * wins / n, 1)
        avg_ret = round(statistics.fmean(rets), 2)
        out.append(
            ArchetypeStats(
                archetype=arch,
                count=n,
                traded=traded,
                wins=wins,
                hit_rate_pct=hit_rate,
                target_rate_pct=round(100.0 * targets / n, 1),
                stop_rate_pct=round(100.0 * stops / n, 1),
                avg_return_pct=avg_ret,
                median_return_pct=round(statistics.median(rets), 2),
                avg_mfe_pct=round(statistics.fmean(mfes), 2) if mfes else 0.0,
                avg_mae_pct=round(statistics.fmean(maes), 2) if maes else 0.0,
                suggested_size=_suggest_size(n, hit_rate, avg_ret),
            )
        )
    out.sort(key=lambda s: (-s.count, -s.avg_return_pct, s.archetype))
    return out


def render_postmortems(items: Sequence[CatalystPostmortem]) -> str:
    if not items:
        return "No new catalyst post-mortems graded."
    lines = [
        f"{'id':<18} {'inst':<6} {'archetype':<22} {'mode':<5} {'outcome':<15} {'ret%':>7} {'MFE%':>7} {'MAE%':>7}",
        "-" * 93,
    ]
    for pm in items:
        mode = "LIVE" if pm.traded else "CF"
        ret = f"{pm.return_pct:+.2f}" if pm.return_pct is not None else "n/a"
        mfe = f"{pm.mfe_pct:+.2f}" if pm.mfe_pct is not None else "n/a"
        mae = f"{pm.mae_pct:+.2f}" if pm.mae_pct is not None else "n/a"
        lines.append(
            f"{pm.catalyst_id:<18} {pm.instrument:<6} {pm.archetype:<22} {mode:<5} {pm.outcome:<15} {ret:>7} {mfe:>7} {mae:>7}"
        )
    return "\n".join(lines)


def render_archetype_stats(stats: Sequence[ArchetypeStats]) -> str:
    if not stats:
        return "No graded catalyst post-mortems yet. Run `trader catalysts postmortem`."
    lines = [
        f"{'archetype':<24} {'n':>3} {'live':>4} {'hit%':>6} {'tgt%':>6} {'stp%':>6} {'avg%':>7} {'med%':>7} {'size':>6}",
        "-" * 77,
    ]
    for s in stats:
        lines.append(
            f"{s.archetype:<24} {s.count:>3} {s.traded:>4} {s.hit_rate_pct:>5.1f}% {s.target_rate_pct:>5.1f}% "
            f"{s.stop_rate_pct:>5.1f}% {s.avg_return_pct:>+6.2f}% {s.median_return_pct:>+6.2f}% {s.suggested_size:>5.0%}"
        )
    return "\n".join(lines)


def postmortem_to_dict(pm: CatalystPostmortem) -> dict[str, Any]:
    return asdict(pm)


def stats_to_dict(stats: Sequence[ArchetypeStats]) -> list[dict[str, Any]]:
    return [asdict(s) for s in stats]
