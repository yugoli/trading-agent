"""Canonical compact context brief synthesized from existing disk stores.

Replaces dumping all 160+ raw ideas into scout prompts with a concise (<80-line) view
covering live deployments, honest trial count & holdout budget, open/stale catalysts,
empirical catalyst base rates, registered strategies, and recent rejected ideas.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from trader import strategies  # noqa: F401
from trader.catalyst_postmortem import POSTMORTEMS_FILE, archetype_stats, load_postmortems
from trader.catalysts import CATALYSTS_FILE, OPEN_CATALYST_STATUSES, load_catalysts
from trader.deploy import DEPLOYMENTS_FILE, load_deployments
from trader.ideas import IDEAS_FILE, load_ideas
from trader.strategy import REGISTRY
from trader.verifier import TRIAL_LEDGER_PATH, VERIFIER_RULES_PATH, TrialLedger, load_verifier_rules


def _trim(text: str, limit: int = 90) -> str:
    clean = " ".join((text or "").split())
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def build_context_brief(
    root: Path = Path("."),
    *,
    max_rejected: int = 25,
    today: dt.date | None = None,
) -> dict[str, Any]:
    ref = today or dt.date.today()

    deployments: list[dict[str, Any]] = []
    dep_path = root / DEPLOYMENTS_FILE
    if dep_path.exists():
        for d in load_deployments(dep_path):
            deployments.append(
                {
                    "strategy": d.strategy,
                    "symbol": d.symbol,
                    "short_symbol": d.short_symbol,
                    "size": d.size,
                    "mode": d.mode,
                }
            )

    registered = sorted(f"{spec.name} ({spec.timeframe}/{spec.session})" for spec in REGISTRY.values())

    open_catalysts: list[dict[str, Any]] = []
    cat_path = root / CATALYSTS_FILE
    if cat_path.exists():
        for c in load_catalysts(cat_path):
            if c.status not in OPEN_CATALYST_STATUSES:
                continue
            try:
                exp_d = dt.date.fromisoformat(c.expires)
                days_left = (exp_d - ref).days
            except ValueError:
                days_left = 0
            open_catalysts.append(
                {
                    "id": c.id,
                    "symbol": c.symbol,
                    "instrument": c.instrument,
                    "direction": c.direction,
                    "archetype": c.archetype,
                    "status": c.status,
                    "expires": c.expires,
                    "stale": days_left < 0,
                    "expiring_soon": 0 <= days_left <= 2,
                    "size": c.size,
                }
            )

    base_rates = [asdict(s) for s in archetype_stats(load_postmortems(root / POSTMORTEMS_FILE))]

    ledger_path = root / TRIAL_LEDGER_PATH
    ideas_path = root / IDEAS_FILE
    rules_path = root / VERIFIER_RULES_PATH
    ledger = TrialLedger(ledger_path)
    trials: dict[str, Any] = {
        "ledger": 0,
        "ideas": 0,
        "external": 0,
        "total": 0,
        "holdout_touches_30d": 0,
        "holdout_touches_ever": 0,
        "holdout_touches_limit": None,
        "holdout_start": None,
    }
    if rules_path.exists():
        try:
            rules = load_verifier_rules(rules_path)
            counts = ledger.trial_count(rules, ideas_path=ideas_path)
            t30, tever = ledger.holdout_touches()
            trials.update(
                {
                    **counts,
                    "holdout_touches_30d": t30,
                    "holdout_touches_ever": tever,
                    "holdout_touches_limit": int(rules["holdout_touches_per_30d"]),
                    "holdout_start": str(rules["holdout_start"]),
                }
            )
        except Exception:
            pass
    else:
        recs = ledger.records()
        n_ledger = sum(1 for r in recs if "dev" in r)
        trials["ledger"] = n_ledger
        trials["total"] = n_ledger

    idea_counts: dict[str, int] = {}
    recent_rejected: list[dict[str, Any]] = []
    if ideas_path.exists():
        ideas = load_ideas(ideas_path)
        idea_counts = dict(Counter(i.status for i in ideas))
        rejected = sorted(
            (i for i in ideas if i.status == "rejected"),
            key=lambda i: (i.created, i.id),
            reverse=True,
        )
        for i in rejected[:max_rejected]:
            recent_rejected.append(
                {
                    "id": i.id,
                    "title": i.title,
                    "symbols": list(i.symbols),
                    "note": _trim(i.note, 90),
                }
            )

    recent_ledger_trials: list[dict[str, Any]] = []
    for rec in ledger.records()[-10:]:
        dev = rec.get("dev") or {}
        recent_ledger_trials.append(
            {
                "kind": rec.get("kind", "verify"),
                "strategy": rec.get("strategy", ""),
                "symbol": rec.get("symbol", ""),
                "dev_sharpe": dev.get("sharpe"),
                "dev_passed": rec.get("dev_passed"),
            }
        )

    return {
        "as_of": ref.isoformat(),
        "deployments": deployments,
        "registered_strategies": registered,
        "open_catalysts": open_catalysts,
        "catalyst_base_rates": base_rates,
        "trials": trials,
        "idea_counts": idea_counts,
        "recent_rejected": recent_rejected,
        "recent_ledger_trials": recent_ledger_trials,
    }


def render_context_brief(brief: dict[str, Any]) -> str:
    lines: list[str] = [f"# Trading Context Brief ({brief['as_of']})", ""]

    # 1. Live deployments
    deps = brief["deployments"]
    lines.append(f"## Live Deployments ({len(deps)})")
    if deps:
        parts = []
        for d in deps:
            sym = f"{d['symbol']}/{d['short_symbol']}" if d.get("short_symbol") else d["symbol"]
            parts.append(f"{d['strategy']}:{sym}({d['size']:.0%})")
        lines.append(", ".join(parts))
    else:
        lines.append("none")
    lines.append("")

    # 2. Trial ledger & holdout budget
    t = brief["trials"]
    lim = t.get("holdout_touches_limit")
    touch_str = f"{t['holdout_touches_30d']}/{lim}" if lim is not None else str(t["holdout_touches_30d"])
    hs = f" | holdout>={t['holdout_start']}" if t.get("holdout_start") else ""
    lines.append("## Trial Ledger & Holdout Budget")
    lines.append(
        f"N={t['total']} (ledger={t['ledger']}, ideas={t['ideas']}, external={t['external']}) | "
        f"touches={touch_str} (30d, {t['holdout_touches_ever']} ever){hs}"
    )
    if t["total"] >= 150:
        lines.append("NOTE: High N inflates luck-only Sharpe; screen with `compare --dev-only` and `verify --coach`.")
    lines.append("")

    # 3. Open catalysts
    cats = brief["open_catalysts"]
    lines.append(f"## Open Catalysts ({len(cats)})")
    if cats:
        for c in cats:
            tag = " [STALE]" if c["stale"] else (" [EXPIRING]" if c["expiring_soon"] else "")
            route = f"{c['symbol']}->{c['instrument']}" if c["instrument"] != c["symbol"] else c["symbol"]
            lines.append(f"- {c['id']} [{c['status']}] {c['archetype']} {route} ({c['direction']}, exp {c['expires']}){tag}")
    else:
        lines.append("none")
    lines.append("")

    # 4. Catalyst base rates
    rates = brief["catalyst_base_rates"]
    lines.append("## Catalyst Base Rates (by archetype)")
    if rates:
        for r in rates:
            lines.append(
                f"- {r['archetype']}: n={r['count']} hit={r['hit_rate_pct']:.0f}% "
                f"avg={r['avg_return_pct']:+.2f}% suggested_size={r['suggested_size']:.0%}"
            )
    else:
        lines.append("none yet (run `trader catalysts postmortem`)")
    lines.append("")

    # 5. Registered strategies
    regs = brief["registered_strategies"]
    lines.append(f"## Registered Strategies ({len(regs)})")
    lines.append(", ".join(regs) if regs else "none")
    lines.append("")

    # 6. Recent rejected ideas
    rej = brief["recent_rejected"]
    counts = brief["idea_counts"]
    cnt_str = " ".join(f"{k}={v}" for k, v in sorted(counts.items())) if counts else "empty"
    lines.append(f"## Recent Rejected Ideas (do NOT re-propose; pool: {cnt_str})")
    if rej:
        for r in rej:
            syms = ",".join(r["symbols"][:4])
            note = f" — {r['note']}" if r["note"] else ""
            lines.append(f"- {r['id']} {r['title']} ({syms}){note}")
    else:
        lines.append("none")

    return "\n".join(lines)
