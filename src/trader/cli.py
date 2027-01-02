"""Command line: list strategies, backtest one, run the paper trader."""

from __future__ import annotations

import argparse
import pathlib
import sys

from dotenv import load_dotenv

from trader import strategies  # noqa: F401  (registers built-ins)
from trader.backtest import DEFAULT_CASH, DEFAULT_COST_BPS, BacktestResult, walk_forward, walk_forward_locked
from trader.bars import BarsError
from trader.catalysts import (
    ARCHETYPES,
    CATALYST_TRANSITIONS,
    CATALYSTS_FILE,
    DIRECTIONS,
    Catalyst,
    CatalystError,
    add_catalyst,
    expire_catalysts,
    load_catalysts,
    render_scan_markdown,
    save_catalysts,
    scan_all_sources,
    set_catalyst_status,
    suggest_instrument,
)
from trader.data import load_bars
from trader.deploy import (
    DEPLOYMENTS_FILE,
    Deployment,
    DeployError,
    add_deployment,
    load_deployments,
    remove_deployment,
    save_deployments,
    shadow_deployment,
)
from trader.ideas import (
    IDEAS_FILE,
    MIN_PROMOTE_SCORE,
    REJECTED_LOG_FILE,
    RUBRIC,
    TRANSITIONS,
    Idea,
    IdeaError,
    add_idea,
    find_similar_ideas,
    grade_idea,
    load_ideas,
    promote,
    ranked,
    record_rejected,
    save_ideas,
    score,
    set_status,
    sync_rejected_log,
    unshelve,
)
from trader.cef import CefError
from trader.market_feeds import FeedError
from trader.options_condor import CondorError
from trader.options_wheel import WheelError
from trader.rails import AccountGuardError, RailsTampered
from trader.strategy import REGISTRY, StrategyError
from trader.verifier import VerifierError

ROW = "{:<12}{:>11}{:>11}{:>8}{:>9}{:>8}{:>8}{:>10}"


def _print_results(symbol: str, results: dict[str, BacktestResult]) -> None:
    print(ROW.format(symbol, "return %", "b&h %", "sharpe", "maxDD %", "trades", "win %", "exposed %"))
    for label, r in results.items():
        print(
            ROW.format(
                label,
                f"{r.return_pct:.2f}",
                f"{r.buy_hold_pct:.2f}",
                f"{r.sharpe:.2f}",
                f"{r.max_drawdown_pct:.2f}",
                r.trades,
                f"{r.win_rate_pct:.0f}",
                f"{r.exposure_pct:.0f}",
            )
        )
        print(f"  {r.start:%Y-%m-%d} -> {r.end:%Y-%m-%d}, {r.bars} bars")


def _backtest(args: argparse.Namespace) -> int:
    from trader.verifier import TRIAL_LEDGER_PATH, TrialLedger, strategy_fingerprint

    spec = REGISTRY[args.strategy]
    timeframe = args.tf or spec.timeframe
    session = args.session or spec.session
    bars = load_bars(args.symbol, timeframe, args.days, args.source, session=session, feed=args.feed)
    if args.holdout_start:
        in_sample, holdout = walk_forward_locked(spec, bars, args.holdout_start, cash=args.cash, cost_bps=args.cost_bps)
        split_label = f"locked holdout >= {args.holdout_start}"
    else:
        in_sample, holdout = walk_forward(spec, bars, args.split, cash=args.cash, cost_bps=args.cost_bps)
        split_label = f"split {args.split:.0%}"
    if not args.no_ledger:
        TrialLedger(TRIAL_LEDGER_PATH).record_trial(
            kind="backtest",
            strategy=spec.name,
            symbol=args.symbol,
            cost_bps=args.cost_bps,
            dev_result=in_sample,
            holdout_result=holdout,
            spec_hash=strategy_fingerprint(spec),
            idea_id=args.idea_id,
        )
    print(f"{spec.name} on {timeframe} bars [{session}], {args.cost_bps} bps/side ({split_label}), source: {spec.source}")
    _print_results(args.symbol.upper(), {"in-sample": in_sample, "holdout": holdout})
    return 0


def _compare(args: argparse.Namespace) -> int:
    from trader.report import (
        print_comparison,
        print_dev_comparison,
        resolve_symbols,
        run_comparison,
        run_comparison_dev_only,
    )
    from trader.verifier import (
        TRIAL_LEDGER_PATH,
        VERIFIER_RULES_PATH,
        TrialLedger,
        load_verifier_rules,
        strategy_fingerprint,
    )

    symbols = resolve_symbols(args.symbols)
    only = {s.strip() for s in args.strategy.split(",") if s.strip()} if args.strategy else None
    ledger = TrialLedger(TRIAL_LEDGER_PATH) if not args.no_ledger else None

    if args.dev_only:
        holdout_start = args.holdout_start or str(load_verifier_rules(VERIFIER_RULES_PATH)["holdout_start"])
        print(f"{args.days} days, {args.cost_bps} bps/side, DEV-ONLY (< {holdout_start}) ({len(symbols)} symbols)")
        dev_rows = run_comparison_dev_only(
            symbols,
            args.days,
            args.source,
            holdout_start,
            args.cost_bps,
            only_strategies=only,
            feed=args.feed,
            min_adv_usd=args.min_adv_m * 1_000_000 if args.min_adv_m is not None else None,
            max_adv_usd=args.max_adv_m * 1_000_000 if args.max_adv_m is not None else None,
        )
        if ledger is not None:
            for row in dev_rows:
                ledger.record_trial(
                    kind="compare",
                    strategy=row.strategy,
                    symbol=row.symbol,
                    cost_bps=args.cost_bps,
                    dev_result=row.dev,
                    holdout_result=None,
                    spec_hash=strategy_fingerprint(REGISTRY[row.strategy]),
                    idea_id=args.idea_id,
                )
        print_dev_comparison(dev_rows, holdout_start)
        return 0

    hold_label = f"locked holdout >= {args.holdout_start}" if args.holdout_start else f"holdout = last {100 - args.split * 100:.0f}% of history"
    print(f"{args.days} days, {args.cost_bps} bps/side, {hold_label} ({len(symbols)} symbols)")
    rows = run_comparison(
        symbols, args.days, args.source, args.split, args.cost_bps,
        only_strategies=only, feed=args.feed, holdout_start=args.holdout_start,
        min_adv_usd=args.min_adv_m * 1_000_000 if args.min_adv_m is not None else None,
        max_adv_usd=args.max_adv_m * 1_000_000 if args.max_adv_m is not None else None,
    )
    if ledger is not None:
        for row in rows:
            ledger.record_trial(
                kind="compare",
                strategy=row.strategy,
                symbol=row.symbol,
                cost_bps=args.cost_bps,
                dev_result=row.in_sample,
                holdout_result=row.holdout,
                spec_hash=strategy_fingerprint(REGISTRY[row.strategy]),
                idea_id=args.idea_id,
            )
    print_comparison(rows, args.risk)
    return 0


def _list(_: argparse.Namespace) -> int:
    for spec in REGISTRY.values():
        print(f"{spec.name:<16}{spec.timeframe:<5}{spec.session:<9}{spec.source}\n    edge: {spec.edge}")
    return 0


def _paper(_: argparse.Namespace) -> int:
    from trader.live import run_paper

    run_paper(load_deployments())
    return 0


def _report(args: argparse.Namespace) -> int:
    from trader.live import build_report

    print(build_report(args.kind, load_deployments()))
    return 0


def _dashboard(args: argparse.Namespace) -> int:
    from trader.dashboard import run_dashboard

    run_dashboard(pathlib.Path("."), host=args.host, port=args.port)
    return 0


def _pair(args: argparse.Namespace) -> int:
    from trader.charts import equity_chart
    from trader.pair import run_pair_backtest, walk_forward_pair
    from trader.sizing import position_fraction
    from trader.verdict import judge
    from trader.verifier import TRIAL_LEDGER_PATH, TrialLedger, strategy_fingerprint

    spec = REGISTRY[args.strategy]
    long_sym, short_sym = args.long_symbol.upper(), args.short_symbol.upper()
    long_bars = load_bars(long_sym, spec.timeframe, args.days, args.source)
    short_bars = load_bars(short_sym, spec.timeframe, args.days, args.source)
    ledger = TrialLedger(TRIAL_LEDGER_PATH) if not args.no_ledger else None
    for cost in args.cost_bps:
        in_sample, holdout = walk_forward_pair(spec, long_bars, short_bars, args.split, cost_bps=cost)
        if ledger is not None:
            ledger.record_trial(
                kind="pair",
                strategy=spec.name,
                symbol=long_sym,
                short_symbol=short_sym,
                cost_bps=cost,
                dev_result=in_sample,
                holdout_result=holdout,
                spec_hash=strategy_fingerprint(spec),
                idea_id=args.idea_id,
            )
        verdict = judge(in_sample, holdout)
        print(f"\n{spec.name} on {long_sym}/{short_sym} {spec.timeframe}, {cost:g} bps/side  (b&h = {long_sym})")
        _print_results(f"{long_sym}/{short_sym}", {"in-sample": in_sample, "holdout": holdout})
        for label, r in (("in-sample", in_sample), ("holdout", holdout)):
            print(
                f"  {label:<10} payoff {r.payoff_ratio:.2f}  PF {r.profit_factor:.2f}  exp/trade {r.expectancy_pct:+.3f}%"
                f"  worst trade -{r.worst_trade_pct:.2f}%  worst day {r.worst_day_pct:.2f}%"
            )
        reasons = "; ".join(verdict.reasons)
        print(f"  verdict: {verdict.label.upper()}" + (f" ({reasons})" if reasons else f", size {position_fraction(holdout):.0%}"))

        full = run_pair_backtest(spec, long_bars, short_bars, cost_bps=cost)
        strategy = (1 + full.daily_returns).cumprod() * 100
        strategy.index = strategy.index.tz_localize(None)
        closes = long_bars["Close"].tz_localize(None).resample("1D").last().dropna()
        cut = long_bars.index[int(len(long_bars) * args.split)].tz_localize(None)
        out = pathlib.Path("reports") / "charts" / f"{spec.name}-{long_sym}-{short_sym}-{cost:g}bps.png"
        equity_chart(strategy, closes / closes.iloc[0] * 100, cut, f"{spec.name} on {long_sym}/{short_sym}, {cost:g} bps/side", out)
        print(f"  chart: {out.resolve()}")
    return 0


def _gate(args: argparse.Namespace) -> int:
    from trader.overfit_gate import RETRO, gate_bars, render_gate, run_gate, seed_prior_looks

    seed_prior_looks()
    if args.action == "retro":
        jobs = [(s, sym, p, "never" if p else "always") for s, sym, p in RETRO]
    else:
        params = {k: float(v) if "." in v else int(v) for k, v in (item.split("=", 1) for item in args.param)}
        jobs = [(args.strategy, args.symbol, params, args.holdout)]
    for strategy, symbol, params, holdout in jobs:
        print(render_gate(run_gate(strategy, symbol, gate_bars, chosen=params, cost_bps=args.cost_bps, open_holdout=holdout)), flush=True)
    return 0


def _deploy(args: argparse.Namespace) -> int:
    current = load_deployments()
    if args.action == "add":
        spec = REGISTRY[args.strategy]
        from trader.overfit_gate import require_gate

        print(require_gate(args.strategy, args.symbol, args.owner_override))
        short_symbol = getattr(args, "short_symbol", None)
        if spec.signed and not short_symbol:
            raise DeployError(f"{args.strategy} is a signed pair strategy; pass --short-symbol <inverse_etf> (e.g. TSLQ, PSQ, SH)")
        if not spec.signed and short_symbol:
            raise DeployError(f"{args.strategy} is long-only; omit --short-symbol")
        current = add_deployment(current, Deployment(args.strategy, args.symbol, args.size, short_symbol), set(REGISTRY))
        save_deployments(DEPLOYMENTS_FILE, current)
    elif args.action == "remove":
        current = remove_deployment(current, args.symbol)
        save_deployments(DEPLOYMENTS_FILE, current)
    elif args.action == "shadow":
        current = shadow_deployment(current, args.symbol)
        save_deployments(DEPLOYMENTS_FILE, current)
    for d in current:
        sym_label = f"{d.symbol}/{d.short_symbol}" if d.short_symbol else d.symbol
        print(f"{d.strategy:<16}{sym_label:<12}{d.size:.0%}{'  shadow' if d.is_shadow else ''}")
    if not current:
        print("nothing deployed")
    elif args.action != "list":
        print("restart the paper runner to apply")
    return 0


def _print_catalysts(items: tuple[Catalyst, ...]) -> None:
    for c in items:
        route = f"{c.symbol} -> {c.instrument}" if c.instrument != c.symbol else c.symbol
        print(f"[{c.status}] {c.id}  {c.archetype}  {route} ({c.direction}, size {c.size:.0%}, stop -{c.stop_pct:g}%, target +{c.target_pct:g}%, exp {c.expires})")
        print(f"    headline: {c.headline}")
        print(f"    source:   {c.source}")
        print(f"    thesis:   {c.thesis}")
        print(f"    entry:    {c.entry_rule}")
        if c.note:
            print(f"    note:     {c.note}")
    if not items:
        print("no catalysts")


def _catalysts(args: argparse.Namespace) -> int:
    if args.action == "scan":
        import datetime as dt
        from trader.report import resolve_symbols

        symbols = resolve_symbols(args.symbols) if args.symbols else None
        items, warnings = scan_all_sources(
            symbols,
            hours=args.hours,
            edgar_days=args.edgar_days,
            include_polymarket=not args.no_prediction_markets,
            include_kalshi=not args.no_prediction_markets,
            include_form4=not args.no_form4,
            form4_days=args.form4_days,
            form4_max_filings=args.form4_max_filings,
            include_short_volume=not args.no_short_volume,
            short_vol_min_z=args.short_vol_min_z,
            include_13f=args.with_13f,
            include_odd_lot=not args.no_odd_lot,
            include_spinoffs=not args.no_spinoffs,
        )
        today = dt.date.today().isoformat()
        md = render_scan_markdown(items, warnings, today)
        print(md)
        if args.out:
            out_path = pathlib.Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(md)
            print(f"wrote: {out_path.resolve()}")
        return 0

    catalysts = load_catalysts()
    if args.action == "postmortem":
        import datetime as dt
        import json

        from trader.catalyst_postmortem import (
            POSTMORTEMS_FILE,
            append_postmortem,
            evaluate_catalyst_postmortem,
            load_postmortems,
            postmortem_to_dict,
            render_postmortems,
        )
        from trader.journal import JOURNAL_FILE, Journal

        ref_today = dt.date.fromisoformat(args.today) if args.today else dt.date.today()
        existing_ids = {pm.catalyst_id for pm in load_postmortems(POSTMORTEMS_FILE)}
        journal = Journal(JOURNAL_FILE) if JOURNAL_FILE.exists() else None
        if args.id:
            targets = tuple(c for c in catalysts if c.id == args.id)
            if not targets:
                raise CatalystError(f"no catalyst with id {args.id!r}")
        else:
            targets = tuple(
                c
                for c in catalysts
                if (c.status in ("closed", "expired") or dt.date.fromisoformat(c.expires) < ref_today)
                and (args.force or c.id not in existing_ids)
            )
        graded = []
        for c in targets:
            fills = journal.slippage_records(strategy=f"catalyst:{c.id}") if journal is not None else ()
            try:
                bars_1d = load_bars(c.instrument, "1d", days=90, source=args.source)
            except Exception:
                bars_1d = None
            pm = evaluate_catalyst_postmortem(c, bars_1d, journal_fills=fills)
            append_postmortem(pm, POSTMORTEMS_FILE)
            graded.append(pm)
        if args.json:
            print(json.dumps([postmortem_to_dict(pm) for pm in graded], indent=2))
        else:
            print(render_postmortems(graded))
        return 0

    if args.action == "stats":
        import json

        from trader.catalyst_postmortem import (
            POSTMORTEMS_FILE,
            archetype_stats,
            load_postmortems,
            render_archetype_stats,
            stats_to_dict,
        )

        stats = archetype_stats(load_postmortems(POSTMORTEMS_FILE))
        if args.json:
            print(json.dumps(stats_to_dict(stats), indent=2))
        else:
            print(render_archetype_stats(stats))
        return 0

    if args.action == "add":
        instrument = args.instrument or suggest_instrument(args.symbol, args.direction)
        new = Catalyst(
            id=args.id,
            created=args.created,
            symbol=args.symbol,
            instrument=instrument,
            direction=args.direction,
            archetype=args.archetype,
            headline=args.headline,
            source=args.source,
            thesis=args.thesis,
            entry_rule=args.entry_rule,
            stop_pct=args.stop_pct,
            target_pct=args.target_pct,
            expires=args.expires,
            size=args.size,
            status=args.status,
            note=args.note,
        )
        save_catalysts(
            CATALYSTS_FILE,
            add_catalyst(catalysts, new, allow_duplicate_symbol=args.allow_duplicate),
        )
        print(f"added catalyst {new.id} ({new.symbol} -> {new.instrument}, {new.archetype}, size {new.size:.0%})")
    elif args.action == "set":
        save_catalysts(CATALYSTS_FILE, set_catalyst_status(catalysts, args.id, args.status, args.note))
        print(f"{args.id} -> {args.status}")
    elif args.action == "expire":
        import datetime as dt

        ref = dt.date.fromisoformat(args.today) if args.today else dt.date.today()
        updated, expired_ids = expire_catalysts(catalysts, ref)
        save_catalysts(CATALYSTS_FILE, updated)
        print(f"expired {len(expired_ids)} catalyst(s): {', '.join(expired_ids) or 'none'}")
    else:
        filtered = tuple(c for c in catalysts if not args.status or c.status == args.status)
        _print_catalysts(filtered)
    return 0


def _parse_grades(text: str) -> dict[str, int]:
    try:
        return {name.strip(): int(value) for name, value in (pair.split("=") for pair in text.split(","))}
    except ValueError as error:
        raise IdeaError(f"grades look like 'edge=4,evidence=3,...' with whole numbers; rubric: {', '.join(RUBRIC)}") from error


def _print_ideas(ideas: tuple[Idea, ...]) -> None:
    for i in ideas:
        grades = " ".join(f"{name}={i.grades[name]}" for name in RUBRIC) if i.grades else "ungraded"
        print(f"[{i.status}] {i.id}  {score(i.grades):.0f}/100  {i.title}  ({', '.join(i.symbols)})")
        print(f"    grades: {grades}\n    source: {i.source}\n    edge:   {i.edge}\n    rules:  {i.rules}")
        if i.capacity_moat:
            print(f"    moat:   {i.capacity_moat}")
        for label, text in (("why", i.rationale), ("note", i.note)):
            if text:
                print(f"    {label + ':':<8}{text}")
    if not ideas:
        print("no ideas")


def _ideas(args: argparse.Namespace) -> int:
    ideas = load_ideas()
    if args.action == "add":
        new = Idea(
            id=args.id, created=args.created, title=args.title, source=args.source, edge=args.edge,
            rules=args.rules, symbols=tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip()),
            grades=_parse_grades(args.grades), rationale=args.rationale,
            capacity_moat=args.capacity_moat,
        )
        save_ideas(
            IDEAS_FILE,
            add_idea(
                ideas,
                new,
                check_similar=not args.allow_similar,
                require_capacity_moat=not args.allow_crowded,
            ),
        )
        print(f"added {new.id} to the pool, score {score(new.grades):.0f}/100")
    elif args.action == "check":
        syms = tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip())
        matches = find_similar_ideas(ideas, args.title, syms, min_similarity=args.min_similarity)
        if not matches:
            print("no similar prior ideas")
        else:
            for item, sim in matches[:10]:
                note = f" | {item.note[:100]}" if item.note else ""
                print(f"[{item.status}] {item.id}  sim={sim:.2f}  {item.title} ({', '.join(item.symbols)}){note}")
    elif args.action == "grade":
        save_ideas(IDEAS_FILE, grade_idea(ideas, args.id, _parse_grades(args.grades), args.rationale))
        print(f"{args.id} graded and back in the pool")
    elif args.action == "promote":
        from trader.charts import ranking_chart, top_ideas_chart

        pool_ids = {i.id for i in ideas if i.status == "graded"}
        if not pool_ids:
            raise IdeaError("no graded ideas waiting; add or grade some first")
        decided = promote(ideas, top=args.top)
        save_ideas(IDEAS_FILE, decided)
        batch = ranked(tuple(i for i in decided if i.id in pool_ids))
        _print_ideas(batch)
        folder = pathlib.Path("reports") / "ideas"
        ranking_chart(batch, folder / f"{args.date}-ranking.png")
        print(f"\nchart: {(folder / f'{args.date}-ranking.png').resolve()}")
        if any(i.status == "proposed" for i in batch):
            top_ideas_chart(batch, folder / f"{args.date}-top.png")
            print(f"chart: {(folder / f'{args.date}-top.png').resolve()}")
        else:
            print(f"nothing scored {MIN_PROMOTE_SCORE:.0f}+; no ideas promoted today")
    elif args.action == "chart":
        from trader.charts import ranking_chart

        batch = ranked(tuple(i for i in ideas if i.created == args.date or i.id.startswith(f"{args.date}-")))
        if not batch:
            raise IdeaError(f"no ideas found for date {args.date}")
        folder = pathlib.Path("reports") / "ideas"
        out = folder / f"{args.date}-ranking.png"
        ranking_chart(batch, out)
        print(f"chart: {out.resolve()}")
    elif args.action == "unshelve":
        updated = unshelve(ideas, min_score=args.min_score)
        moved = [after.id for before, after in zip(ideas, updated) if before.status != after.status]
        save_ideas(IDEAS_FILE, updated)
        print(f"returned {len(moved)} shelved idea(s) scoring >={args.min_score:g} to graded: {', '.join(moved) or 'none'}")
    elif args.action == "set":
        updated = set_status(ideas, args.id, args.status, args.note)
        save_ideas(IDEAS_FILE, updated)
        if args.status == "rejected":
            sync_rejected_log(updated, REJECTED_LOG_FILE)
        print(f"{args.id} -> {args.status}")
    elif args.action == "log-reject":
        created = args.created or dt.date.today().isoformat()
        new = Idea(
            id=args.id,
            created=created,
            title=args.title,
            source=args.source,
            edge=args.edge,
            rules=args.rules,
            symbols=tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip()),
            status="rejected",
            note=args.note,
        )
        updated = record_rejected(ideas, new, check_similar=not args.allow_similar)
        save_ideas(IDEAS_FILE, updated)
        out = sync_rejected_log(updated, REJECTED_LOG_FILE)
        print(f"logged rejected idea {new.id} -> {IDEAS_FILE} and {out}")
    elif args.action == "sync-rejected":
        out = sync_rejected_log(ideas, pathlib.Path(args.out))
        n_rej = sum(1 for i in ideas if i.status == "rejected")
        print(f"synced {n_rej} rejected ideas -> {out}")
    else:
        _print_ideas(ranked(tuple(i for i in ideas if not args.status or i.status == args.status)))
    return 0


def _chart(args: argparse.Namespace) -> int:
    import pandas as pd

    from trader.backtest import run_backtest
    from trader.charts import equity_chart

    spec = REGISTRY[args.strategy]
    symbol = args.symbol.upper()
    bars = load_bars(symbol, spec.timeframe, args.days, args.source)
    result = run_backtest(spec, bars, cost_bps=args.cost_bps)
    strategy = (1 + result.daily_returns).cumprod() * 100
    closes = bars["Close"].tz_localize(None).resample("1D").last().dropna()
    benchmark = closes / closes.iloc[0] * 100
    holdout_start = (
        pd.Timestamp(args.holdout_start)
        if args.holdout_start
        else bars.index[int(len(bars) * args.split)].tz_localize(None)
    )
    out = pathlib.Path("reports") / "charts" / f"{spec.name}-{symbol}.png"
    equity_chart(strategy, benchmark, holdout_start, f"{spec.name} on {symbol}, {args.cost_bps:g} bps/side", out)
    print(f"chart: {out.resolve()}")
    return 0


def _slippage(args: argparse.Namespace) -> int:
    from trader.journal import Journal
    from trader.slippage import render_slippage_report

    journal = Journal()
    if args.reconcile:
        from trader.live import reconcile_paper_slippage

        n = reconcile_paper_slippage(journal=journal, fetch_bar_open=not args.no_bars)
        print(f"reconciled {n} paper fill(s) from Alpaca\n")
    records = journal.slippage_records(symbol=args.symbol or None, strategy=args.strategy or None)
    print(render_slippage_report(records, assumed_bps=args.assumed_bps))
    return 0


def _forward(args: argparse.Namespace) -> int:
    import json

    from trader.deploy import load_deployments
    from trader.forward import audit_forward, forward_audit_to_dict, render_forward_audit
    from trader.journal import Journal

    journal = Journal()
    if args.reconcile:
        from trader.live import reconcile_paper_slippage

        n = reconcile_paper_slippage(journal=journal, fetch_bar_open=not args.no_bars)
        print(f"reconciled {n} paper order(s) from Alpaca\n")

    deployments = load_deployments()
    bar_cache: dict[tuple[str, str, str], pd.DataFrame | None] = {}

    def _loader(symbol: str, timeframe: str, session: str) -> pd.DataFrame | None:
        key = (symbol, timeframe, session)
        if key not in bar_cache:
            try:
                bar_cache[key] = load_bars(symbol, timeframe, args.days, args.source, session=session, feed=args.feed)
            except BarsError:
                bar_cache[key] = None
        return bar_cache[key]

    audit = audit_forward(
        journal,
        deployments,
        bar_loader=_loader if args.with_replay else None,
        cost_bps=args.cost_bps,
        include_catalysts=args.include_catalysts,
    )
    if args.json:
        print(json.dumps(forward_audit_to_dict(audit), indent=2, default=str))
    else:
        print(render_forward_audit(audit))
    return 0


def _verify(args: argparse.Namespace) -> int:
    import json

    from trader.verifier import (
        TRIAL_LEDGER_PATH,
        TrialLedger,
        coach_view,
        load_verifier_rules,
        render_verification,
        verify_strategy,
    )

    spec = REGISTRY[args.strategy]
    timeframe = args.tf or spec.timeframe
    session = args.session or spec.session
    rules_path = pathlib.Path(args.rules)
    rules = load_verifier_rules(rules_path)
    ledger = TrialLedger(TRIAL_LEDGER_PATH)
    bars = load_bars(args.symbol, timeframe, args.days, args.source, session=session, feed=args.feed)
    short_bars = (
        load_bars(args.short_symbol, timeframe, args.days, args.source, session=session, feed=args.feed)
        if args.short_symbol
        else None
    )
    check_holdout = args.check_holdout and not args.coach
    rep = verify_strategy(
        spec,
        bars,
        rules,
        ledger,
        symbol=args.symbol,
        cash=args.cash,
        cost_bps=args.cost_bps,
        check_holdout=check_holdout,
        record=not args.dry_run,
        rules_path=rules_path,
        short_bars=short_bars,
        short_symbol=args.short_symbol,
        idea_id=args.idea_id,
    )
    if args.pool and not spec.signed:
        from dataclasses import asdict, replace

        from trader.backtest import run_backtest, split_locked
        from trader.report import pool_overfit_audit, resolve_symbols
        from trader.strategy import target_positions

        pool_syms = list(dict.fromkeys([args.symbol.upper(), *resolve_symbols(args.pool)]))
        pool_rets = {args.symbol.upper(): rep.dev.daily_returns}
        for psym in pool_syms:
            if psym == args.symbol.upper():
                continue
            try:
                pbars = load_bars(psym, timeframe, args.days, args.source, session=session, feed=args.feed)
                pdev, _ = split_locked(pbars, rules["holdout_start"])
                ptgt = target_positions(spec, pbars).loc[pdev.index]
                pres = run_backtest(spec, pdev, cash=args.cash, cost_bps=args.cost_bps, target=ptgt)
                pool_rets[psym] = pres.daily_returns
            except (BarsError, ValueError):
                continue
        audit = pool_overfit_audit(pool_rets)
        if audit is not None:
            pool_cscv, pool_spa = audit
            rep.record["pool_cscv"] = asdict(pool_cscv)
            rep.record["pool_spa"] = asdict(pool_spa)
            rep = replace(rep, pool_cscv=pool_cscv, pool_spa=pool_spa)
    if args.coach:
        print(json.dumps(coach_view(rep.record), indent=2))
    else:
        print(render_verification(rep))
    return 0 if (rep.holdout_passed if check_holdout else rep.dev_passed) else 2


def _rails(args: argparse.Namespace) -> int:
    from trader.rails import RAILS_HASH_PATH, RAILS_PATH, load_rails, rails_hash, write_rails_hash

    if args.action == "lock":
        digest = write_rails_hash(RAILS_PATH, RAILS_HASH_PATH)
        print(f"locked {RAILS_PATH} -> {RAILS_HASH_PATH} ({digest[:16]}...)")
        return 0
    rails = load_rails(RAILS_PATH, RAILS_HASH_PATH, verify=True)
    digest = rails_hash(RAILS_PATH)
    print(
        f"rails OK ({digest[:16]}...): max_pos=${rails.max_position_usd:g}  "
        f"max_daily_loss=${rails.max_daily_loss_usd:g}  max_dd=${rails.max_drawdown_usd:g}  "
        f"max_orders={rails.max_orders_per_day}  max_bar_age={rails.max_bar_age_s:g}s  "
        f"paper_only={rails.paper_only}"
    )
    return 0


def _regime(args: argparse.Namespace) -> int:
    from trader.crash_monitor import (
        CRASH_MONITOR_FILE,
        fetch_live_snapshot,
        load_snapshot,
        render_snapshot,
        save_snapshot,
    )

    if args.refresh:
        snap = fetch_live_snapshot()
        if not args.no_save:
            save_snapshot(snap, CRASH_MONITOR_FILE)
        print(render_snapshot(snap))
        if not args.no_save:
            from trader.market_feeds import (
                CFTC_TFF_HISTORY_FILE,
                VIX_TERM_HISTORY_FILE,
                refresh_cftc_history,
                refresh_vix_term_history,
            )

            try:
                vdf = refresh_vix_term_history()
                print(f"\ncached {len(vdf)} VIX term rows -> {VIX_TERM_HISTORY_FILE}")
            except Exception as error:
                print(f"\nwarning: VIX term history refresh failed: {error}", file=sys.stderr)
            try:
                cdf = refresh_cftc_history()
                print(f"cached {len(cdf)} CFTC TFF rows -> {CFTC_TFF_HISTORY_FILE}")
            except Exception as error:
                print(f"warning: CFTC TFF history refresh failed: {error}", file=sys.stderr)
        if args.with_cef:
            from trader.cef import ALL_CEF_UNIVERSE, CEF_DISCOUNTS_FILE, refresh_cef_discounts, render_cef_scan, scan_cef_discounts

            try:
                df = refresh_cef_discounts(ALL_CEF_UNIVERSE, path=CEF_DISCOUNTS_FILE)
                print(f"\ncached {len(df)} CEF discount rows across {df['symbol'].nunique()} funds -> {CEF_DISCOUNTS_FILE}")
                print(render_cef_scan(scan_cef_discounts(CEF_DISCOUNTS_FILE)))
            except Exception as error:
                print(f"\nwarning: CEF discount refresh failed: {error}", file=sys.stderr)
        return 0
    snap = load_snapshot(CRASH_MONITOR_FILE, max_age_days=None)
    if snap is None:
        print("No macro/credit regime snapshot cached yet. Run `trader regime --refresh` to fetch FRED + Yahoo signals.")
        return 0
    print(render_snapshot(snap))
    return 0


def _zero_dte(args: argparse.Namespace) -> int:
    from trader.zero_dte_shadow import (
        ShadowLedger,
        render_cycle,
        render_status,
        run_shadow_cycle,
        run_shadow_loop,
    )

    ledger = ShadowLedger()
    if args.action == "status":
        print(render_status(ledger.load_positions()))
        return 0
    if args.action == "run":
        if args.cycles == 1:
            res = run_shadow_cycle(symbol=args.symbol, feed=args.feed, width=args.width, ledger=ledger)
            print(render_cycle(res))
            return 0
        run_shadow_loop(
            symbol=args.symbol,
            feed=args.feed,
            width=args.width,
            interval_sec=args.interval,
            max_cycles=args.cycles if args.cycles > 0 else None,
            ledger=ledger,
        )
        return 0
    return 1


def _condor(args: argparse.Namespace) -> int:
    import datetime as dt

    from trader.options_condor import (
        OPTIONS_LEDGER_PATH,
        OptionsLedger,
        backtest_weekly_condor,
        fetch_live_condor_quote,
        render_backtest,
        render_ledger,
        render_live_quote,
    )

    if args.action == "ledger":
        ledger = OptionsLedger(OPTIONS_LEDGER_PATH)
        print(render_ledger(ledger.records()))
        return 0

    if args.action == "skew":
        from trader.market_feeds import fetch_options_positioning, render_options_positioning

        syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        items = [fetch_options_positioning(s) for s in syms]
        print(render_options_positioning(items))
        return 0

    if args.action == "backtest":
        import yfinance as yf

        sym = args.symbol.upper()
        vol_ticker = "^VXN" if sym == "QQQ" else "^VIX"
        start = (dt.date.today() - dt.timedelta(days=args.days)).isoformat()
        raw = yf.download([sym, vol_ticker], start=start, auto_adjust=True, progress=False)["Close"].dropna()
        vix_3m_ratio = None
        vix_term_df = None
        if args.use_term_filter or args.vol_filter == "har_full":
            from trader.market_feeds import fetch_vix_term_history

            vix_term_df = fetch_vix_term_history(("VIX", "VIX3M", "VVIX"))
            if args.use_term_filter and "VIX" in vix_term_df.columns and "VIX3M" in vix_term_df.columns:
                vix_3m_ratio = (vix_term_df["VIX"] / vix_term_df["VIX3M"]).dropna()
        res = backtest_weekly_condor(
            raw[sym],
            raw[vol_ticker],
            symbol=sym,
            sleeve_usd=args.sleeve,
            width=args.width,
            target_put_delta=args.put_delta,
            target_call_delta=args.call_delta,
            vix_3m_ratio=vix_3m_ratio,
            max_vix_3m_ratio=args.max_vix_3m,
            vol_filter_mode=args.vol_filter,
            vix_term_df=vix_term_df,
            vol_margin=args.vol_margin,
        )
        print(render_backtest(res))
        return 0

    # plan: read-only live Alpaca Level 3 chain + mid quote vs BS model
    if args.log_shadow:
        import pandas as pd

        from trader.strategies import _calendar

        today = dt.date.today()
        if not _calendar.is_trading_day(pd.Timestamp(today)):
            print(f"market closed {today}; skipped condor shadow run")
            return 0

    from alpaca.data.historical.option import OptionHistoricalDataClient

    from trader.live import _paper_client, _require_keys

    key, secret = _require_keys()
    trading_client = _paper_client()
    opt_data_client = OptionHistoricalDataClient(key, secret)
    exp = dt.date.fromisoformat(args.expiry) if args.expiry else None
    quote = fetch_live_condor_quote(
        trading_client,
        opt_data_client,
        symbol=args.symbol,
        width=args.width,
        target_put_delta=args.put_delta,
        target_call_delta=args.call_delta,
        expiry=exp,
    )
    print(render_live_quote(quote))
    if args.log_shadow:
        ledger = OptionsLedger(OPTIONS_LEDGER_PATH)
        ledger.append(quote, mode="shadow")
        print(f"\nlogged shadow entry to {OPTIONS_LEDGER_PATH}")
    return 0


def _wheel(args: argparse.Namespace) -> int:
    import datetime as dt

    from trader.options_wheel import (
        WHEEL_LEDGER_PATH,
        WheelLedger,
        backtest_wheel,
        fetch_live_wheel_quote,
        render_live_wheel_quote,
        render_wheel_backtest,
        render_wheel_backtest_table,
        render_wheel_ledger,
        render_wheel_scan,
        scan_wheel_candidates,
    )
    from trader.report import resolve_symbols

    if args.action == "ledger":
        print(render_wheel_ledger(WheelLedger(WHEEL_LEDGER_PATH).records()))
        return 0

    if args.action == "scan":
        syms = resolve_symbols(args.symbols)
        vix_3m_ratio = None
        try:
            from trader.market_feeds import fetch_vix_term_structure

            vix_3m_ratio = fetch_vix_term_structure().ratio_vix_3m
        except Exception:
            pass
        rows, warns = scan_wheel_candidates(
            syms,
            min_price=args.min_price,
            max_price=args.max_price,
            min_dte=args.min_dte,
            max_dte=args.max_dte,
            target_put_delta=args.delta,
            min_oi=args.min_oi,
            max_spread_pct=args.max_spread_pct,
            vix_3m_ratio=vix_3m_ratio,
        )
        print(render_wheel_scan(rows, warns))
        return 0

    if args.action == "backtest":
        import yfinance as yf

        from trader.events import load_calendar

        syms = resolve_symbols(args.symbols)
        start = (dt.date.today() - dt.timedelta(days=args.days)).isoformat()
        vix_ser = None
        try:
            vraw = yf.download("^VIX", start=start, auto_adjust=True, progress=False)["Close"]
            vix_ser = vraw.iloc[:, 0] if hasattr(vraw, "iloc") and getattr(vraw, "ndim", 1) == 2 else vraw
        except Exception:
            pass
        vix_3m_ratio = None
        if args.use_term_filter:
            try:
                from trader.market_feeds import fetch_vix_term_history

                vdf = fetch_vix_term_history(("VIX", "VIX3M"))
                vix_3m_ratio = (vdf["VIX"] / vdf["VIX3M"]).dropna()
            except Exception:
                pass
        cal = load_calendar()
        earn_kinds = frozenset({"earnings_bmo", "earnings_amc"})
        results = []
        for sym in syms:
            try:
                raw = yf.download(sym, start=start, auto_adjust=True, progress=False)["Close"]
                closes = raw.iloc[:, 0] if hasattr(raw, "iloc") and getattr(raw, "ndim", 1) == 2 else raw
                ed = cal.days(earn_kinds, sym)
                results.append(
                    backtest_wheel(
                        closes,
                        symbol=sym,
                        vix=vix_ser,
                        vix_3m_ratio=vix_3m_ratio,
                        earnings_dates=ed,
                        target_put_delta=args.delta,
                        target_call_delta=args.delta,
                        target_dte=args.dte,
                        take_profit_frac=args.tp,
                        iv_premium=args.iv_premium,
                        max_vix_3m_ratio=args.max_vix_3m,
                    )
                )
            except Exception as err:
                print(f"warn: {sym} skipped: {err}", file=sys.stderr)
        if len(results) == 1:
            print(render_wheel_backtest(results[0]))
        else:
            print(render_wheel_backtest_table(results))
        return 0

    # plan: read-only Alpaca L3 quote vs BS model
    if args.log_shadow:
        import pandas as pd

        from trader.strategies import _calendar

        today = dt.date.today()
        if not _calendar.is_trading_day(pd.Timestamp(today)):
            print(f"market closed {today}; skipped wheel shadow run")
            return 0

    from alpaca.data.historical.option import OptionHistoricalDataClient

    from trader.events import load_calendar
    from trader.live import _paper_client, _require_keys

    key, secret = _require_keys()
    trading_client = _paper_client()
    opt_data_client = OptionHistoricalDataClient(key, secret)
    exp = dt.date.fromisoformat(args.expiry) if args.expiry else None
    ed = load_calendar().days(frozenset({"earnings_bmo", "earnings_amc"}), args.symbol.upper())
    quote = fetch_live_wheel_quote(
        trading_client,
        opt_data_client,
        symbol=args.symbol,
        target_put_delta=args.delta,
        min_dte=args.min_dte,
        max_dte=args.max_dte,
        expiry=exp,
        earnings_dates=ed,
    )
    print(render_live_wheel_quote(quote))
    if args.log_shadow:
        WheelLedger(WHEEL_LEDGER_PATH).append(quote, mode="shadow")
        print(f"\nlogged shadow entry to {WHEEL_LEDGER_PATH}")
    return 0


def _cef(args: argparse.Namespace) -> int:
    from trader.cef import ALL_CEF_UNIVERSE, CEF_DISCOUNTS_FILE, refresh_cef_discounts, render_cef_scan, scan_cef_discounts

    if args.action == "refresh":
        syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else list(ALL_CEF_UNIVERSE)
        df = refresh_cef_discounts(syms, days=args.days, path=CEF_DISCOUNTS_FILE)
        print(f"cached {len(df)} CEF discount rows across {df['symbol'].nunique()} funds -> {CEF_DISCOUNTS_FILE}")
    print(render_cef_scan(scan_cef_discounts(CEF_DISCOUNTS_FILE)))
    return 0


def _feeds(args: argparse.Namespace) -> int:
    from trader.catalysts import DEFAULT_SHORT_VOL_WATCHLIST
    from trader.market_feeds import (
        CFTC_TFF_HISTORY_FILE,
        VIX_TERM_HISTORY_FILE,
        fetch_13f_consensus,
        fetch_cftc_positioning,
        fetch_finra_short_volume,
        fetch_form4_insider_buys,
        fetch_options_positioning,
        fetch_vix_term_structure,
        refresh_cftc_history,
        refresh_vix_term_history,
        render_13f_consensus,
        render_cftc_positioning,
        render_form4_report,
        render_options_positioning,
        render_short_volume,
        render_vix_term,
    )
    from trader.report import resolve_symbols

    if args.action == "refresh":
        vix_df = refresh_vix_term_history()
        vix_span = f"{vix_df.index.min().date()}..{vix_df.index.max().date()}" if not vix_df.empty else "empty"
        print(f"cached {len(vix_df)} VIX term rows ({vix_span}) -> {VIX_TERM_HISTORY_FILE}")
        cftc_df = refresh_cftc_history(years=args.cftc_years)
        cftc_span = (
            f"{cftc_df['report_date'].min()}..{cftc_df['report_date'].max()}"
            if not cftc_df.empty
            else "empty"
        )
        mkts = cftc_df["market"].nunique() if not cftc_df.empty else 0
        print(f"cached {len(cftc_df)} CFTC TFF rows across {mkts} markets ({cftc_span}) -> {CFTC_TFF_HISTORY_FILE}")
        return 0
    if args.action == "vix":
        print(render_vix_term(fetch_vix_term_structure(years=args.years)))
        return 0
    if args.action == "cftc":
        markets = None if args.markets == "all" else [m.strip() for m in args.markets.split(",") if m.strip()]
        print(render_cftc_positioning(fetch_cftc_positioning(markets, years=args.years)))
        return 0
    if args.action == "skew":
        syms = resolve_symbols(args.symbols)
        print(render_options_positioning([fetch_options_positioning(s) for s in syms]))
        return 0
    if args.action == "form4":
        syms = resolve_symbols(args.symbols) if args.symbols else None
        buys, clusters = fetch_form4_insider_buys(
            days=args.days,
            max_filings=args.max_filings,
            min_dollars=args.min_dollars,
            symbols=syms,
        )
        print(render_form4_report(buys, clusters))
        return 0
    if args.action == "short-vol":
        syms = resolve_symbols(args.symbols) if args.symbols else list(DEFAULT_SHORT_VOL_WATCHLIST)
        wl, top = fetch_finra_short_volume(syms, window=args.window)
        print(render_short_volume(wl, top))
        return 0
    if args.action == "13f":
        funds = None if args.funds == "all" else [f.strip() for f in args.funds.split(",") if f.strip()]
        print(render_13f_consensus(fetch_13f_consensus(funds, top=args.top)))
        return 0

    # all: run zero-key official market feeds, degrading gracefully per feed
    syms = resolve_symbols(args.symbols)
    tasks: list[tuple[str, callable]] = [
        ("vix", lambda: render_vix_term(fetch_vix_term_structure())),
        ("cftc", lambda: render_cftc_positioning(fetch_cftc_positioning())),
        ("skew", lambda: render_options_positioning([fetch_options_positioning(s) for s in syms])),
        ("short-vol", lambda: render_short_volume(*fetch_finra_short_volume(list(DEFAULT_SHORT_VOL_WATCHLIST)))),
        ("form4", lambda: render_form4_report(*fetch_form4_insider_buys(days=2, max_filings=300))),
    ]
    if args.with_13f:
        tasks.append(("13f", lambda: render_13f_consensus(fetch_13f_consensus())))
    blocks: list[str] = []
    for name, fn in tasks:
        try:
            blocks.append(fn())
        except Exception as exc:
            blocks.append(f"[{name}] failed: {exc}")
    print("\n\n".join(blocks))
    return 0


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="trader")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="show registered strategies").set_defaults(run=_list)

    bt = sub.add_parser("backtest", help="walk-forward backtest of one strategy")
    bt.add_argument("strategy", choices=sorted(REGISTRY))
    bt.add_argument("symbol")
    bt.add_argument("--tf", help="bar size; defaults to the strategy's own")
    bt.add_argument("--session", choices=["rth", "extended", "23x5"], help="trading session filter")
    bt.add_argument("--feed", default="auto", choices=["auto", "iex", "sip", "delayed_sip", "overnight", "boats"])
    bt.add_argument("--days", type=int, default=59)
    bt.add_argument("--source", default="auto", choices=["auto", "alpaca", "yahoo"])
    bt.add_argument("--split", type=float, default=0.7)
    bt.add_argument("--holdout-start", default="", help="fixed holdout cutoff YYYY-MM-DD (overrides --split)")
    bt.add_argument("--cash", type=float, default=DEFAULT_CASH)
    bt.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS)
    bt.add_argument("--idea-id", default="", help="optional idea id to link in trial ledger")
    bt.add_argument("--no-ledger", action="store_true", help="do not append to registry/trials.jsonl")
    bt.set_defaults(run=_backtest)

    cmp = sub.add_parser("compare", help="walk-forward every strategy across several symbols")
    cmp.add_argument("symbols", help="comma-separated or @core/@mega/@sectors/@macro/@highbeta/@midcap/@all/@expanded")
    cmp.add_argument("--strategy", default="", help="optional comma-separated strategy names to filter")
    cmp.add_argument("--days", type=int, default=365)
    cmp.add_argument("--source", default="auto", choices=["auto", "alpaca", "yahoo"])
    cmp.add_argument("--feed", default="auto", choices=["auto", "iex", "sip", "delayed_sip", "overnight", "boats"])
    cmp.add_argument("--split", type=float, default=0.7)
    cmp.add_argument("--holdout-start", default="", help="fixed holdout cutoff YYYY-MM-DD (overrides --split)")
    cmp.add_argument("--dev-only", action="store_true", help="screen strictly on dev bars before holdout_start (holdout blind)")
    cmp.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS)
    cmp.add_argument("--risk", type=float, default=0.01, help="fraction of equity risked per trade, for sizing")
    cmp.add_argument("--min-adv-m", type=float, default=None, help="minimum 20d avg daily dollar volume in $M")
    cmp.add_argument("--max-adv-m", type=float, default=None, help="maximum 20d avg daily dollar volume in $M (e.g. 50 for fund-uninvestable cap)")
    cmp.add_argument("--idea-id", default="", help="optional idea id to link in trial ledger")
    cmp.add_argument("--no-ledger", action="store_true", help="do not append to registry/trials.jsonl")
    cmp.set_defaults(run=_compare)

    sub.add_parser("paper", help="run every deployed strategy on the Alpaca PAPER account").set_defaults(run=_paper)

    rep = sub.add_parser("report", help="status of every deployed strategy")
    rep.add_argument("kind", choices=["midday", "eod"])
    rep.set_defaults(run=_report)

    dash = sub.add_parser("dashboard", help="run the local/VPN web dashboard")
    dash.add_argument("--host", default="0.0.0.0", help="bind address (default 0.0.0.0 for LAN + VPN)")
    dash.add_argument("--port", type=int, default=8787, help="HTTP port (default 8787)")
    dash.set_defaults(run=_dashboard)

    dep = sub.add_parser("deploy", help="manage which strategies run on paper")
    dep_sub = dep.add_subparsers(dest="action", required=True)
    dep_sub.add_parser("list")
    dep_add = dep_sub.add_parser("add")
    dep_add.add_argument("strategy", choices=sorted(REGISTRY))
    dep_add.add_argument("symbol")
    dep_add.add_argument("--short-symbol", default=None, help="inverse ETF for signed pair strategies (e.g. TSLQ, PSQ, SH)")
    dep_add.add_argument("--size", type=float, required=True, help="fraction of MAX_POSITION_USD, from compare")
    dep_add.add_argument("--owner-override", default="", help="OWNER ONLY: reason for deploying without a PAPER gate record")
    dep_sub.add_parser("remove").add_argument("symbol")
    dep_sub.add_parser("shadow", help="stop new entries, keep logging signals, let an open position exit").add_argument("symbol")

    gate = sub.add_parser("gate", help="overfit gate: locked holdout, PBO, reality check, DSR, drawdown reshuffle, plateau")
    gate_sub = gate.add_subparsers(dest="action", required=True)
    gate_run = gate_sub.add_parser("run", help="gate one strategy/symbol")
    gate_run.add_argument("strategy")
    gate_run.add_argument("symbol")
    gate_run.add_argument("--param", action="append", default=[], metavar="KEY=VALUE", help="non-default setting, must be in the matrix")
    gate_run.add_argument("--holdout", default="if-clean", choices=["if-clean", "always", "never"])
    gate_retro = gate_sub.add_parser("retro", help="gate deployed sleeves and December compare-clearers")
    for p in (gate_run, gate_retro):
        p.add_argument("--cost-bps", type=float, default=None, help="per side; defaults to the family's assumption")
    gate.set_defaults(run=_gate)
    dep.set_defaults(run=_deploy)

    cat = sub.add_parser("catalysts", help="live catalyst scanner & tactical event-driven sleeve")
    cat_sub = cat.add_subparsers(dest="action", required=True)
    cat_scan = cat_sub.add_parser("scan", help="scan Alpaca News, SEC EDGAR 8-K/13D/Form 4, FINRA short volume, Polymarket & Kalshi")
    cat_scan.add_argument("--symbols", default="", help="optional comma-separated symbols or @universe filter for news")
    cat_scan.add_argument("--hours", type=int, default=24, help="news lookback hours (default 24)")
    cat_scan.add_argument("--edgar-days", type=int, default=3, help="SEC EDGAR lookback days (default 3)")
    cat_scan.add_argument("--no-prediction-markets", action="store_true", help="skip Polymarket/Kalshi scan")
    cat_scan.add_argument("--no-form4", action="store_true", help="skip SEC EDGAR Form 4 open-market insider buys")
    cat_scan.add_argument("--form4-days", type=int, default=2, help="EDGAR daily Form 4 index days (default 2)")
    cat_scan.add_argument("--form4-max-filings", type=int, default=300, help="cap on Form 4 filings opened (default 300)")
    cat_scan.add_argument("--no-short-volume", action="store_true", help="skip FINRA Reg SHO short-volume scan")
    cat_scan.add_argument("--short-vol-min-z", type=float, default=2.0, help="min |z-score| to flag short-volume spike (default 2.0)")
    cat_scan.add_argument("--with-13f", action="store_true", help="include quarterly SEC 13F-HR institutional consensus scan")
    cat_scan.add_argument("--no-odd-lot", action="store_true", help="skip SEC EDGAR SC TO odd-lot tender scan")
    cat_scan.add_argument("--no-spinoffs", action="store_true", help="skip SEC EDGAR Form 10 spin-off scan")
    cat_scan.add_argument("--out", default="", help="optional path to save markdown report")
    cat_sub.add_parser("list").add_argument("--status", choices=sorted(CATALYST_TRANSITIONS))
    cat_add = cat_sub.add_parser("add", help="add a structured tactical event setup (requires stop, target, expiry)")
    for flag in ("id", "created", "symbol", "headline", "source", "thesis", "entry-rule", "expires"):
        cat_add.add_argument(f"--{flag}", required=True)
    cat_add.add_argument("--instrument", default="", help="traded ticker; defaults to symbol or inverse proxy")
    cat_add.add_argument("--direction", required=True, choices=sorted(DIRECTIONS))
    cat_add.add_argument("--archetype", required=True, choices=sorted(ARCHETYPES))
    cat_add.add_argument("--stop-pct", type=float, required=True)
    cat_add.add_argument("--target-pct", type=float, required=True)
    cat_add.add_argument("--size", type=float, default=0.10, help="fraction of MAX_POSITION_USD (capped at 0.20)")
    cat_add.add_argument("--status", default="proposed", choices=["detected", "proposed"])
    cat_add.add_argument("--note", default="")
    cat_add.add_argument("--allow-duplicate", action="store_true", help="allow adding even if open catalyst exists for same symbol/direction")
    cat_set = cat_sub.add_parser("set", help="update catalyst status")
    cat_set.add_argument("id")
    cat_set.add_argument("status", choices=sorted(CATALYST_TRANSITIONS))
    cat_set.add_argument("--note", default="")
    cat_exp = cat_sub.add_parser("expire", help="mark catalysts past their expiry date as expired")
    cat_exp.add_argument("--today", default="", help="override reference date YYYY-MM-DD")
    cat_pm = cat_sub.add_parser("postmortem", help="grade closed/expired/past-expiry catalysts into registry/catalyst_postmortems.jsonl")
    cat_pm.add_argument("--today", default="", help="override reference date YYYY-MM-DD")
    cat_pm.add_argument("--id", default="", help="grade a single catalyst id")
    cat_pm.add_argument("--source", default="auto", choices=["auto", "alpaca", "yahoo"])
    cat_pm.add_argument("--force", action="store_true", help="re-grade catalysts that already have a post-mortem")
    cat_pm.add_argument("--json", action="store_true", help="print JSON output")
    cat_st = cat_sub.add_parser("stats", help="show empirical hit rates and suggested sizes by catalyst archetype")
    cat_st.add_argument("--json", action="store_true", help="print JSON output")
    cat.set_defaults(run=_catalysts)

    idea = sub.add_parser("ideas", help="idea queue: proposed -> approved -> backtested -> paper")
    idea_sub = idea.add_subparsers(dest="action", required=True)
    idea_sub.add_parser("list").add_argument("--status", choices=sorted(TRANSITIONS))
    idea_add = idea_sub.add_parser("add", help="add a graded idea to the pool")
    for flag in ("id", "created", "title", "source", "edge", "rules", "symbols", "grades", "rationale"):
        idea_add.add_argument(f"--{flag}", required=True)
    idea_add.add_argument("--capacity-moat", default="", help="why $500M+ funds skip it (ADV cap, <$2B cap, odd-lot cap, mandate exclusion)")
    idea_add.add_argument("--allow-crowded", action="store_true", help="bypass mandatory capacity-moat check")
    idea_add.add_argument("--allow-similar", action="store_true", help="bypass fuzzy duplicate guard")
    idea_chk = idea_sub.add_parser("check", help="check if a candidate title/symbols resembles prior ideas")
    idea_chk.add_argument("--title", required=True)
    idea_chk.add_argument("--symbols", default="")
    idea_chk.add_argument("--min-similarity", type=float, default=0.60)
    idea_grade = idea_sub.add_parser("grade", help="grade an ungraded idea")
    idea_grade.add_argument("id")
    idea_grade.add_argument("--grades", required=True)
    idea_grade.add_argument("--rationale", required=True)
    idea_promote = idea_sub.add_parser("promote", help="queue the top graded ideas for backtest, shelve the rest, draw charts")
    idea_promote.add_argument("--date", required=True, help="YYYY-MM-DD, used in chart file names")
    idea_promote.add_argument("--top", type=int, default=10, help="max ideas scoring 60+ to queue for backtest (default 10)")
    idea_chart = idea_sub.add_parser("chart", help="redraw the daily ranking chart with final post-backtest outcomes")
    idea_chart.add_argument("--date", required=True, help="YYYY-MM-DD, matches idea created date / id prefix")
    idea_unshelve = idea_sub.add_parser("unshelve", help="return high-scoring shelved ideas back to graded")
    idea_unshelve.add_argument("--min-score", type=float, default=MIN_PROMOTE_SCORE)
    idea_set = idea_sub.add_parser("set")
    idea_set.add_argument("id")
    idea_set.add_argument("status", choices=sorted(TRANSITIONS))
    idea_set.add_argument("--note", default="")
    idea_log_rej = idea_sub.add_parser("log-reject", help="log a rejected ad-hoc strategy directly into ideas.json and REJECTED.md")
    idea_log_rej.add_argument("--id", required=True)
    idea_log_rej.add_argument("--title", required=True)
    idea_log_rej.add_argument("--note", required=True, help="why it failed (key numbers + verdict)")
    idea_log_rej.add_argument("--symbols", default="")
    idea_log_rej.add_argument("--source", default="ad-hoc test")
    idea_log_rej.add_argument("--edge", default="")
    idea_log_rej.add_argument("--rules", default="")
    idea_log_rej.add_argument("--created", default="", help="YYYY-MM-DD (defaults to today)")
    idea_log_rej.add_argument("--allow-similar", action="store_true", help="bypass fuzzy duplicate guard")
    idea_sync_rej = idea_sub.add_parser("sync-rejected", help="regenerate REJECTED.md from all rejected ideas in ideas.json")
    idea_sync_rej.add_argument("--out", default=str(REJECTED_LOG_FILE))
    idea.set_defaults(run=_ideas)

    chart = sub.add_parser("chart", help="equity curve of a strategy vs buy & hold, holdout marked")
    chart.add_argument("strategy", choices=sorted(REGISTRY))
    chart.add_argument("symbol")
    chart.add_argument("--days", type=int, default=700)
    chart.add_argument("--source", default="auto", choices=["auto", "alpaca", "yahoo"])
    chart.add_argument("--split", type=float, default=0.7)
    chart.add_argument("--holdout-start", default="", help="fixed holdout cutoff YYYY-MM-DD (overrides --split)")
    chart.add_argument("--cost-bps", type=float, default=2.0)
    chart.set_defaults(run=_chart)

    slip = sub.add_parser("slippage", help="audit realized paper fill slippage vs backtest assumptions")
    slip.add_argument("--reconcile", action="store_true", help="fetch actual fills from Alpaca for unreconciled orders")
    slip.add_argument("--no-bars", action="store_true", help="skip fetching 1m bars for next-bar-open reference")
    slip.add_argument("--symbol", default="", help="filter by symbol")
    slip.add_argument("--strategy", default="", help="filter by strategy")
    slip.add_argument("--assumed-bps", type=float, default=DEFAULT_COST_BPS, help="backtest cost assumption per side")
    slip.set_defaults(run=_slippage)

    fwd = sub.add_parser("forward", help="honest paper scoreboard: live + retired sleeves, fill rate, backtest stretch, replay parity")
    fwd.add_argument("--reconcile", action="store_true", help="reconcile fills & terminal unfilled orders from Alpaca first")
    fwd.add_argument("--no-bars", action="store_true", help="skip 1m bar lookup during --reconcile")
    fwd.add_argument("--with-replay", action="store_true", help="load history for backtest stretch percentile, years-to-t2, and signal parity")
    fwd.add_argument("--days", type=int, default=700, help="history days for --with-replay")
    fwd.add_argument("--source", default="auto", choices=["auto", "alpaca", "yahoo"])
    fwd.add_argument("--feed", default="auto", choices=["auto", "iex", "sip", "delayed_sip", "overnight", "boats"])
    fwd.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS)
    fwd.add_argument("--include-catalysts", action="store_true", help="include Track B catalyst:* sleeves")
    fwd.add_argument("--json", action="store_true")
    fwd.set_defaults(run=_forward)

    ver = sub.add_parser("verify", help="two-stage verifier: DSR, trial ledger, folds, cost stress, locked holdout")
    ver.add_argument("strategy", choices=sorted(REGISTRY))
    ver.add_argument("symbol")
    ver.add_argument("--tf", help="bar size; defaults to the strategy's own")
    ver.add_argument("--session", choices=["rth", "extended", "23x5"], help="trading session filter")
    ver.add_argument("--feed", default="auto", choices=["auto", "iex", "sip", "delayed_sip", "overnight", "boats"])
    ver.add_argument("--days", type=int, default=700)
    ver.add_argument("--source", default="auto", choices=["auto", "alpaca", "yahoo"])
    ver.add_argument("--cash", type=float, default=DEFAULT_CASH)
    ver.add_argument("--cost-bps", type=float, default=2.0)
    ver.add_argument("--rules", default="config/verifier.json", help="verifier rules JSON path")
    ver.add_argument("--short-symbol", default="", help="inverse ETF leg for signed pair strategies (e.g. TSLQ, PSQ, SH)")
    ver.add_argument("--idea-id", default="", help="optional idea id to link in trial ledger")
    ver.add_argument("--pool", default="", help="optional comma-separated symbols or @universe for dev CSCV PBO & Hansen SPA")
    ver.add_argument("--check-holdout", action="store_true", help="spend 1 holdout touch if dev passes")
    ver.add_argument("--coach", action="store_true", help="print dev-only coach_view JSON (strips holdout; for bounded refinement)")
    ver.add_argument("--dry-run", action="store_true", help="do not append to registry/trials.jsonl")
    ver.set_defaults(run=_verify)

    def _context(args: argparse.Namespace) -> int:
        import json

        from trader.context import build_context_brief, render_context_brief

        brief = build_context_brief(pathlib.Path("."), max_rejected=args.max_rejected)
        if args.json:
            print(json.dumps(brief, indent=2))
        else:
            print(render_context_brief(brief))
        return 0

    ctx = sub.add_parser("context", help="canonical compact context brief for scout/research runs")
    ctx_sub = ctx.add_subparsers(dest="action", required=True)
    ctx_brief = ctx_sub.add_parser("brief", help="print live deployments, trials, open catalysts, base rates, and recent rejects")
    ctx_brief.add_argument("--max-rejected", type=int, default=25)
    ctx_brief.add_argument("--json", action="store_true")
    ctx.set_defaults(run=_context)

    rl = sub.add_parser("rails", help="verify or re-lock SHA-256 hash on config/rails.json")
    rl_sub = rl.add_subparsers(dest="action", required=True)
    rl_sub.add_parser("check", help="verify config/rails.json matches config/rails.sha256")
    rl_sub.add_parser("lock", help="re-record config/rails.sha256 after intentional owner edits")
    rl.set_defaults(run=_rails)

    reg = sub.add_parser("regime", help="macro/credit crash-monitor overlay (FRED OAS + VIX + breadth)")
    reg.add_argument("--refresh", action="store_true", help="fetch latest FRED + Yahoo data and save snapshot")
    reg.add_argument("--no-save", action="store_true", help="print refreshed snapshot without writing data/crash_monitor.json")
    reg.add_argument("--with-cef", action="store_true", help="also refresh data/cef_discounts.csv (17-fund @cef NAV cache)")
    reg.set_defaults(run=_regime)

    cnd = sub.add_parser("condor", help="weekly iron condor options sleeve (BS model, RV<=VXN filter, Alpaca L3 quotes)")
    cnd_sub = cnd.add_subparsers(dest="action", required=True)
    cnd_plan = cnd_sub.add_parser("plan", help="read-only live plan comparing BS model credit vs Alpaca L3 mid")
    cnd_plan.add_argument("--symbol", default="QQQ")
    cnd_plan.add_argument("--width", type=float, default=10.0)
    cnd_plan.add_argument("--put-delta", type=float, default=0.20)
    cnd_plan.add_argument("--call-delta", type=float, default=0.10)
    cnd_plan.add_argument("--expiry", default="", help="override YYYY-MM-DD expiry (defaults to next weekly Friday)")
    cnd_plan.add_argument("--log-shadow", action="store_true", help="append model-vs-mid snapshot to registry/options_ledger.jsonl")
    cnd_bt = cnd_sub.add_parser("backtest", help="modeled BS weekly iron condor backtest (Fri entry, 50% TP, RV<=VXN)")
    cnd_bt.add_argument("--symbol", default="QQQ")
    cnd_bt.add_argument("--days", type=int, default=1825, help="lookback calendar days (default 5 yrs)")
    cnd_bt.add_argument("--sleeve", type=float, default=10_000.0)
    cnd_bt.add_argument("--width", type=float, default=10.0)
    cnd_bt.add_argument("--put-delta", type=float, default=0.20)
    cnd_bt.add_argument("--call-delta", type=float, default=0.10)
    cnd_bt.add_argument("--use-term-filter", action="store_true", help="skip weeks when Cboe VIX/VIX3M > --max-vix-3m")
    cnd_bt.add_argument("--max-vix-3m", type=float, default=1.0, help="max VIX/VIX3M ratio allowed when --use-term-filter is set")
    cnd_bt.add_argument("--vol-filter", default="rv20", choices=["rv20", "har", "har_full", "always"], help="realized-vol filter mode")
    cnd_bt.add_argument("--vol-margin", type=float, default=0.0, help="require IV - RV_metric >= margin (decimal, e.g. 0.02 = 2 vol pts)")
    cnd_skew = cnd_sub.add_parser("skew", help="show live 30d 25-delta skew and top OI pins via Yahoo")
    cnd_skew.add_argument("--symbols", default="SPY,QQQ")
    cnd_sub.add_parser("ledger", help="show model vs live broker mid vs fill ledger")
    cnd.set_defaults(run=_condor)

    whl = sub.add_parser("wheel", help="small-cap/BDC VRP options wheel (backtest, live Yahoo scan, read-only Alpaca L3 plan)")
    whl_sub = whl.add_subparsers(dest="action", required=True)
    whl_bt = whl_sub.add_parser("backtest", help="modeled daily mark-to-market wheel backtest vs Buy & Hold")
    whl_bt.add_argument("symbols", help="comma-separated symbols or @bdc/@smallcap")
    whl_bt.add_argument("--days", type=int, default=1825)
    whl_bt.add_argument("--delta", type=float, default=0.25)
    whl_bt.add_argument("--dte", type=int, default=35)
    whl_bt.add_argument("--tp", type=float, default=0.50)
    whl_bt.add_argument("--iv-premium", type=float, default=0.05)
    whl_bt.add_argument("--use-term-filter", action="store_true")
    whl_bt.add_argument("--max-vix-3m", type=float, default=1.0)
    whl_sc = whl_sub.add_parser("scan", help="scan live Yahoo option chains for VRP/spread/OI/earnings-clean CSPs")
    whl_sc.add_argument("--symbols", default="@bdc,@smallcap")
    whl_sc.add_argument("--min-price", type=float, default=10.0)
    whl_sc.add_argument("--max-price", type=float, default=40.0)
    whl_sc.add_argument("--min-dte", type=int, default=25)
    whl_sc.add_argument("--max-dte", type=int, default=45)
    whl_sc.add_argument("--delta", type=float, default=0.25)
    whl_sc.add_argument("--min-oi", type=int, default=200)
    whl_sc.add_argument("--max-spread-pct", type=float, default=8.0)
    whl_pl = whl_sub.add_parser("plan", help="read-only Alpaca L3 CSP quote vs BS model")
    whl_pl.add_argument("symbol")
    whl_pl.add_argument("--delta", type=float, default=0.25)
    whl_pl.add_argument("--min-dte", type=int, default=25)
    whl_pl.add_argument("--max-dte", type=int, default=45)
    whl_pl.add_argument("--expiry", default="")
    whl_pl.add_argument("--log-shadow", action="store_true")
    whl_sub.add_parser("ledger", help="show wheel model vs live broker mid ledger")
    whl.set_defaults(run=_wheel)

    zd = sub.add_parser("zero-dte", help="read-only 0DTE credit spread shadow runner (SPXW / SPY)")
    zd_sub = zd.add_subparsers(dest="action", required=True)
    zd_run = zd_sub.add_parser("run", help="run 1-min 0DTE shadow loop (read-only, zero orders)")
    zd_run.add_argument("--symbol", default="^SPX", help="underlying ticker (^SPX for SPXW or SPY)")
    zd_run.add_argument("--feed", default="yfinance", choices=["yfinance", "alpaca", "schwab"], help="quote feed (yfinance=15m delayed SPXW, alpaca=live SPY, schwab=live SPXW)")
    zd_run.add_argument("--width", type=float, default=None, help="long wing width (default 50 for ^SPX, 5 for SPY)")
    zd_run.add_argument("--interval", type=int, default=60, help="poll interval seconds (default 60)")
    zd_run.add_argument("--cycles", type=int, default=0, help="number of cycles (0 = run until 16:02 ET)")
    zd_sub.add_parser("status", help="show open/closed 0DTE shadow positions and P&L")
    zd.set_defaults(run=_zero_dte)

    cef = sub.add_parser("cef", help="closed-end fund (CEF) NAV discount cache and scanner")
    cef_sub = cef.add_subparsers(dest="action", required=True)
    cef_ref = cef_sub.add_parser("refresh", help="download Yahoo CEF closes + X<SYM>X NAVs into data/cef_discounts.csv")
    cef_ref.add_argument("--symbols", default="", help="optional comma-separated CEF tickers (defaults to 17-fund @cef)")
    cef_ref.add_argument("--days", type=int, default=3650, help="history lookback days (default 10 yrs)")
    cef_sub.add_parser("scan", help="rank @cef funds by current 252d discount-to-NAV z-score")
    cef.set_defaults(run=_cef)

    fds = sub.add_parser("feeds", help="zero-key official feeds: Cboe VIX term, CFTC, skew, Form 4, FINRA short vol, 13F")
    fds_sub = fds.add_subparsers(dest="action", required=True)
    fds_ref = fds_sub.add_parser("refresh", help="cache multi-year Cboe VIX term + CFTC TFF CSVs for strategy backtesting")
    fds_ref.add_argument("--cftc-years", type=int, default=15, help="years of weekly CFTC TFF history (default 15)")
    fds_vix = fds_sub.add_parser("vix", help="Cboe VIX9D/VIX/VIX3M/VIX6M/VVIX term structure")
    fds_vix.add_argument("--years", type=int, default=3)
    fds_cftc = fds_sub.add_parser("cftc", help="CFTC Leveraged Funds TFF futures positioning")
    fds_cftc.add_argument("--years", type=int, default=3)
    fds_cftc.add_argument("--markets", default="all", help="comma-separated CFTC market labels or 'all'")
    fds_skew = fds_sub.add_parser("skew", help="Yahoo 30d 25-delta option skew & top OI pins")
    fds_skew.add_argument("--symbols", default="SPY,QQQ")
    fds_f4 = fds_sub.add_parser("form4", help="SEC EDGAR Form 4 open-market insider buys (code P)")
    fds_f4.add_argument("--days", type=int, default=2)
    fds_f4.add_argument("--max-filings", type=int, default=300)
    fds_f4.add_argument("--min-dollars", type=float, default=25_000.0)
    fds_f4.add_argument("--symbols", default="")
    fds_sv = fds_sub.add_parser("short-vol", help="FINRA Reg SHO daily short-sale volume vs 20d norm")
    fds_sv.add_argument("--symbols", default="")
    fds_sv.add_argument("--window", type=int, default=20)
    fds_13f = fds_sub.add_parser("13f", help="SEC 13F-HR institutional consensus adds & cuts")
    fds_13f.add_argument("--funds", default="all")
    fds_13f.add_argument("--top", type=int, default=15)
    fds_all = fds_sub.add_parser("all", help="run all daily official market feeds")
    fds_all.add_argument("--symbols", default="SPY,QQQ")
    fds_all.add_argument("--with-13f", action="store_true")
    fds.set_defaults(run=_feeds)

    def _portfolio(args: argparse.Namespace) -> int:
        import json
        from dataclasses import asdict

        import pandas as pd

        from trader.backtest import run_backtest, split_locked
        from trader.portfolio import analyze_portfolio, render_portfolio_audit
        from trader.strategy import target_positions

        deps = load_deployments()
        if not deps:
            print("No deployments found in deployments.json.")
            return 0
        cache_dir = pathlib.Path("data/cache/audit_bars")

        def _load_sym_bars(sym: str, tf: str, session: str, days: int) -> pd.DataFrame:
            if args.offline:
                matches = sorted(cache_dir.glob(f"{sym.upper()}_{tf}_*.pkl.gz"))
                if not matches:
                    raise BarsError(f"offline cache missing {sym} {tf} in {cache_dir}")
                df = pd.read_pickle(matches[0])
                df.attrs["symbol"] = sym.upper()
                df.attrs["session"] = session
                return df
            return load_bars(sym, tf, days, args.source, session=session)

        dev_streams: dict[str, pd.Series] = {}
        ho_streams: dict[str, pd.Series] = {}
        weights: dict[str, float] = {}
        for d in deps:
            spec = REGISTRY[d.strategy]
            days = 2500 if spec.timeframe == "1d" else 1800
            bars = _load_sym_bars(d.symbol, spec.timeframe, spec.session, days)
            dev_b, ho_b = split_locked(bars, args.holdout_start)
            full_tgt = target_positions(spec, bars)
            d_res = run_backtest(spec, dev_b, cost_bps=args.cost_bps, target=full_tgt.loc[dev_b.index])
            h_res = run_backtest(spec, ho_b, cost_bps=args.cost_bps, target=full_tgt.loc[ho_b.index])
            label = f"{d.strategy}/{d.symbol}"
            dev_streams[label] = d_res.daily_returns
            ho_streams[label] = h_res.daily_returns
            weights[label] = float(d.size)

        spy_dev: pd.Series | None = None
        spy_ho: pd.Series | None = None
        try:
            spy_b = _load_sym_bars("SPY", "1d", "rth", 2500)
            sd_b, sh_b = split_locked(spy_b, args.holdout_start)
            spy_dev = sd_b["Close"].pct_change().dropna()
            spy_ho = sh_b["Close"].pct_change().dropna()
        except BarsError:
            pass

        dev_audit = analyze_portfolio(dev_streams, weights, benchmark=spy_dev)
        ho_audit = analyze_portfolio(ho_streams, weights, benchmark=spy_ho)
        if args.json:
            print(json.dumps({"dev": asdict(dev_audit), "holdout": asdict(ho_audit)}, indent=2))
        else:
            print(render_portfolio_audit(dev_audit, title=f"DEV Portfolio Audit (< {args.holdout_start})"))
            print("\n" + "=" * 78 + "\n")
            print(render_portfolio_audit(ho_audit, title=f"HOLDOUT Portfolio Audit (>= {args.holdout_start})"))
        return 0

    pf = sub.add_parser("portfolio", help="correlation, weighting comparison & marginal Sharpe across deployments.json")
    pf.add_argument("--holdout-start", default="2025-01-01")
    pf.add_argument("--cost-bps", type=float, default=2.0)
    pf.add_argument("--source", default="auto", choices=["auto", "alpaca", "yahoo"])
    pf.add_argument("--offline", action="store_true", help="load bars from data/cache/audit_bars/ without network I/O")
    pf.add_argument("--json", action="store_true")
    pf.set_defaults(run=_portfolio)

    pair = sub.add_parser("pair", help="walk-forward a signed strategy on a long/inverse ETF pair, with charts")
    pair.add_argument("strategy", choices=sorted(n for n, s in REGISTRY.items() if s.signed))
    pair.add_argument("long_symbol")
    pair.add_argument("short_symbol")
    pair.add_argument("--days", type=int, default=700)
    pair.add_argument("--source", default="auto", choices=["auto", "alpaca", "yahoo"])
    pair.add_argument("--split", type=float, default=0.7)
    pair.add_argument("--cost-bps", type=float, nargs="+", default=[2.0, 5.0])
    pair.add_argument("--idea-id", default="", help="optional idea id to link in trial ledger")
    pair.add_argument("--no-ledger", action="store_true", help="do not append to registry/trials.jsonl")
    pair.set_defaults(run=_pair)

    args = parser.parse_args()
    try:
        return args.run(args)
    except (
        BarsError, StrategyError, DeployError, IdeaError, CatalystError,
        CefError, CondorError, WheelError, FeedError, VerifierError, RailsTampered, AccountGuardError, ValueError,
    ) as error:  # PairError is a ValueError
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
