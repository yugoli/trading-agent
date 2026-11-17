"""Command line: list strategies, backtest one, run the paper trader."""

from __future__ import annotations

import argparse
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
from trader.ideas import IDEAS_FILE, TRANSITIONS, Idea, IdeaError, add_idea, load_ideas, save_ideas, set_status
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
    bars = load_bars(args.symbol, timeframe, args.days, args.source)
    in_sample, holdout = walk_forward(spec, bars, args.split, cash=args.cash, cost_bps=args.cost_bps)
    print(f"{spec.name} on {timeframe} bars, {args.cost_bps} bps/side, source: {spec.source}")
    _print_results(args.symbol.upper(), {"in-sample": in_sample, "holdout": holdout})
    return 0


def _compare(args: argparse.Namespace) -> int:
    from trader.report import print_comparison, run_comparison

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    print(f"{args.days} days, {args.cost_bps} bps/side, holdout = last {100 - args.split * 100:.0f}% of history")
    print_comparison(run_comparison(symbols, args.days, args.source, args.split, args.cost_bps), args.risk)
    return 0


def _list(_: argparse.Namespace) -> int:
    for spec in REGISTRY.values():
        print(f"{spec.name:<16}{spec.timeframe:<5}{spec.source}\n    edge: {spec.edge}")
    return 0


def _paper(_: argparse.Namespace) -> int:
    from trader.live import run_paper

    run_paper(load_deployments())
    return 0


def _report(args: argparse.Namespace) -> int:
    from trader.live import build_report

    print(build_report(args.kind, load_deployments()))
    return 0


def _deploy(args: argparse.Namespace) -> int:
    current = load_deployments()
    if args.action == "add":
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


def _ideas(args: argparse.Namespace) -> int:
    ideas = load_ideas()
    if args.action == "add":
        new = Idea(
            id=args.id, created=args.created, title=args.title, source=args.source, edge=args.edge,
            rules=args.rules, symbols=tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip()),
        )
        save_ideas(IDEAS_FILE, add_idea(ideas, new))
        print(f"added {new.id}")
    elif args.action == "set":
        save_ideas(IDEAS_FILE, set_status(ideas, args.id, args.status, args.note))
        print(f"{args.id} -> {args.status}")
    else:
        shown = [i for i in ideas if not args.status or i.status == args.status]
        for i in shown:
            print(f"[{i.status}] {i.id}  {i.title}  ({', '.join(i.symbols)})")
            print(f"    source: {i.source}\n    edge:   {i.edge}\n    rules:  {i.rules}")
            if i.note:
                print(f"    note:   {i.note}")
        if not shown:
            print("no ideas")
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
    bt.add_argument("--days", type=int, default=59)
    bt.add_argument("--source", default="auto", choices=["auto", "alpaca", "yahoo"])
    bt.add_argument("--split", type=float, default=0.7)
    bt.add_argument("--cash", type=float, default=DEFAULT_CASH)
    bt.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS)
    bt.set_defaults(run=_backtest)

    cmp = sub.add_parser("compare", help="walk-forward every strategy across several symbols")
    cmp.add_argument("symbols", help="comma-separated, e.g. SPY,QQQ,AAPL")
    cmp.add_argument("--days", type=int, default=365)
    cmp.add_argument("--source", default="auto", choices=["auto", "alpaca", "yahoo"])
    cmp.add_argument("--split", type=float, default=0.7)
    cmp.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS)
    cmp.add_argument("--risk", type=float, default=0.01, help="fraction of equity risked per trade, for sizing")
    cmp.set_defaults(run=_compare)

    sub.add_parser("paper", help="run every deployed strategy on the Alpaca PAPER account").set_defaults(run=_paper)

    rep = sub.add_parser("report", help="status of every deployed strategy")
    rep.add_argument("kind", choices=["midday", "eod"])
    rep.set_defaults(run=_report)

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
    idea_add = idea_sub.add_parser("add")
    for flag in ("id", "created", "title", "source", "edge", "rules", "symbols"):
        idea_add.add_argument(f"--{flag}", required=True)
    idea_set = idea_sub.add_parser("set")
    idea_set.add_argument("id")
    idea_set.add_argument("status", choices=sorted(TRANSITIONS))
    idea_set.add_argument("--note", default="")
    idea.set_defaults(run=_ideas)

    args = parser.parse_args()
    try:
        return args.run(args)
    except (BarsError, StrategyError, DeployError, IdeaError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
