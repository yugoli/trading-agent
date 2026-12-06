"""Command line: list strategies, backtest one, run the paper trader."""

from __future__ import annotations

import argparse
import pathlib
import sys

from dotenv import load_dotenv

from trader import strategies  # noqa: F401  (registers built-ins)
from trader.backtest import DEFAULT_CASH, DEFAULT_COST_BPS, BacktestResult, walk_forward
from trader.bars import BarsError
from trader.data import load_bars
from trader.deploy import (
    DEPLOYMENTS_FILE,
    Deployment,
    DeployError,
    add_deployment,
    load_deployments,
    remove_deployment,
    save_deployments,
)
from trader.ideas import (
    IDEAS_FILE,
    MIN_PROMOTE_SCORE,
    RUBRIC,
    TRANSITIONS,
    Idea,
    IdeaError,
    add_idea,
    grade_idea,
    load_ideas,
    promote,
    ranked,
    save_ideas,
    score,
    set_status,
    unshelve,
)
from trader.strategy import REGISTRY, StrategyError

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
    spec = REGISTRY[args.strategy]
    timeframe = args.tf or spec.timeframe
    session = args.session or spec.session
    bars = load_bars(args.symbol, timeframe, args.days, args.source, session=session, feed=args.feed)
    in_sample, holdout = walk_forward(spec, bars, args.split, cash=args.cash, cost_bps=args.cost_bps)
    print(f"{spec.name} on {timeframe} bars [{session}], {args.cost_bps} bps/side, source: {spec.source}")
    _print_results(args.symbol.upper(), {"in-sample": in_sample, "holdout": holdout})
    return 0


def _compare(args: argparse.Namespace) -> int:
    from trader.report import print_comparison, resolve_symbols, run_comparison

    symbols = resolve_symbols(args.symbols)
    only = {s.strip() for s in args.strategy.split(",") if s.strip()} if args.strategy else None
    print(f"{args.days} days, {args.cost_bps} bps/side, holdout = last {100 - args.split * 100:.0f}% of history ({len(symbols)} symbols)")
    print_comparison(
        run_comparison(symbols, args.days, args.source, args.split, args.cost_bps, only_strategies=only, feed=args.feed),
        args.risk,
    )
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

    spec = REGISTRY[args.strategy]
    long_sym, short_sym = args.long_symbol.upper(), args.short_symbol.upper()
    long_bars = load_bars(long_sym, spec.timeframe, args.days, args.source)
    short_bars = load_bars(short_sym, spec.timeframe, args.days, args.source)
    for cost in args.cost_bps:
        in_sample, holdout = walk_forward_pair(spec, long_bars, short_bars, args.split, cost_bps=cost)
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


def _deploy(args: argparse.Namespace) -> int:
    current = load_deployments()
    if args.action == "add":
        if REGISTRY[args.strategy].signed:
            raise DeployError(f"{args.strategy} trades a long/inverse pair; the paper runner only handles one long-only symbol so far")
        current = add_deployment(current, Deployment(args.strategy, args.symbol, args.size), set(REGISTRY))
        save_deployments(DEPLOYMENTS_FILE, current)
    elif args.action == "remove":
        current = remove_deployment(current, args.symbol)
        save_deployments(DEPLOYMENTS_FILE, current)
    for d in current:
        print(f"{d.strategy:<16}{d.symbol:<7}{d.size:.0%}")
    if not current:
        print("nothing deployed")
    elif args.action != "list":
        print("restart the paper runner to apply")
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
        )
        save_ideas(IDEAS_FILE, add_idea(ideas, new))
        print(f"added {new.id} to the pool, score {score(new.grades):.0f}/100")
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
    elif args.action == "unshelve":
        updated = unshelve(ideas, min_score=args.min_score)
        moved = [after.id for before, after in zip(ideas, updated) if before.status != after.status]
        save_ideas(IDEAS_FILE, updated)
        print(f"returned {len(moved)} shelved idea(s) scoring >={args.min_score:g} to graded: {', '.join(moved) or 'none'}")
    elif args.action == "set":
        save_ideas(IDEAS_FILE, set_status(ideas, args.id, args.status, args.note))
        print(f"{args.id} -> {args.status}")
    else:
        _print_ideas(ranked(tuple(i for i in ideas if not args.status or i.status == args.status)))
    return 0


def _chart(args: argparse.Namespace) -> int:
    from trader.backtest import run_backtest
    from trader.charts import equity_chart

    spec = REGISTRY[args.strategy]
    symbol = args.symbol.upper()
    bars = load_bars(symbol, spec.timeframe, args.days, args.source)
    result = run_backtest(spec, bars, cost_bps=args.cost_bps)
    strategy = (1 + result.daily_returns).cumprod() * 100
    closes = bars["Close"].tz_localize(None).resample("1D").last().dropna()
    benchmark = closes / closes.iloc[0] * 100
    holdout_start = bars.index[int(len(bars) * args.split)].tz_localize(None)
    out = pathlib.Path("reports") / "charts" / f"{spec.name}-{symbol}.png"
    equity_chart(strategy, benchmark, holdout_start, f"{spec.name} on {symbol}, {args.cost_bps:g} bps/side", out)
    print(f"chart: {out.resolve()}")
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
    bt.add_argument("--cash", type=float, default=DEFAULT_CASH)
    bt.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS)
    bt.set_defaults(run=_backtest)

    cmp = sub.add_parser("compare", help="walk-forward every strategy across several symbols")
    cmp.add_argument("symbols", help="comma-separated or @core / @mega / @all, e.g. SPY,QQQ or @core")
    cmp.add_argument("--strategy", default="", help="optional comma-separated strategy names to filter")
    cmp.add_argument("--days", type=int, default=365)
    cmp.add_argument("--source", default="auto", choices=["auto", "alpaca", "yahoo"])
    cmp.add_argument("--feed", default="auto", choices=["auto", "iex", "sip", "delayed_sip", "overnight", "boats"])
    cmp.add_argument("--split", type=float, default=0.7)
    cmp.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS)
    cmp.add_argument("--risk", type=float, default=0.01, help="fraction of equity risked per trade, for sizing")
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
    dep_add.add_argument("--size", type=float, required=True, help="fraction of MAX_POSITION_USD, from compare")
    dep_sub.add_parser("remove").add_argument("symbol")
    dep.set_defaults(run=_deploy)

    idea = sub.add_parser("ideas", help="idea queue: proposed -> approved -> backtested -> paper")
    idea_sub = idea.add_subparsers(dest="action", required=True)
    idea_sub.add_parser("list").add_argument("--status", choices=sorted(TRANSITIONS))
    idea_add = idea_sub.add_parser("add", help="add a graded idea to the pool")
    for flag in ("id", "created", "title", "source", "edge", "rules", "symbols", "grades", "rationale"):
        idea_add.add_argument(f"--{flag}", required=True)
    idea_grade = idea_sub.add_parser("grade", help="grade an ungraded idea")
    idea_grade.add_argument("id")
    idea_grade.add_argument("--grades", required=True)
    idea_grade.add_argument("--rationale", required=True)
    idea_promote = idea_sub.add_parser("promote", help="propose the top graded ideas, shelve the rest, draw charts")
    idea_promote.add_argument("--date", required=True, help="YYYY-MM-DD, used in chart file names")
    idea_promote.add_argument("--top", type=int, default=10, help="max ideas scoring 60+ to promote (default 10)")
    idea_unshelve = idea_sub.add_parser("unshelve", help="return high-scoring shelved ideas back to graded")
    idea_unshelve.add_argument("--min-score", type=float, default=MIN_PROMOTE_SCORE)
    idea_set = idea_sub.add_parser("set")
    idea_set.add_argument("id")
    idea_set.add_argument("status", choices=sorted(TRANSITIONS))
    idea_set.add_argument("--note", default="")
    idea.set_defaults(run=_ideas)

    chart = sub.add_parser("chart", help="equity curve of a strategy vs buy & hold, holdout marked")
    chart.add_argument("strategy", choices=sorted(REGISTRY))
    chart.add_argument("symbol")
    chart.add_argument("--days", type=int, default=700)
    chart.add_argument("--source", default="auto", choices=["auto", "alpaca", "yahoo"])
    chart.add_argument("--split", type=float, default=0.7)
    chart.add_argument("--cost-bps", type=float, default=2.0)
    chart.set_defaults(run=_chart)

    pair = sub.add_parser("pair", help="walk-forward a signed strategy on a long/inverse ETF pair, with charts")
    pair.add_argument("strategy", choices=sorted(n for n, s in REGISTRY.items() if s.signed))
    pair.add_argument("long_symbol")
    pair.add_argument("short_symbol")
    pair.add_argument("--days", type=int, default=700)
    pair.add_argument("--source", default="auto", choices=["auto", "alpaca", "yahoo"])
    pair.add_argument("--split", type=float, default=0.7)
    pair.add_argument("--cost-bps", type=float, nargs="+", default=[2.0, 5.0])
    pair.set_defaults(run=_pair)

    args = parser.parse_args()
    try:
        return args.run(args)
    except (BarsError, StrategyError, DeployError, IdeaError, ValueError) as error:  # PairError is a ValueError
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
