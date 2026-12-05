"""Compare every strategy across symbols and commit to a verdict on each pair."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from trader.backtest import BacktestResult, walk_forward
from trader.data import load_bars
from trader.sizing import DEFAULT_RISK_PER_TRADE, position_fraction
from trader.strategy import REGISTRY
from trader.verdict import Verdict, correlated_pairs, judge

ROW = "{:<16}{:<6}{:>8}{:>8}{:>8}{:>7}{:>7}{:>7}{:>8}{:>8}  {}"


@dataclass(frozen=True)
class Comparison:
    strategy: str
    symbol: str
    in_sample: BacktestResult
    holdout: BacktestResult
    verdict: Verdict

    @property
    def label(self) -> str:
        return f"{self.strategy}/{self.symbol}"


def run_comparison(symbols: list[str], days: int, source: str, split: float, cost_bps: float) -> list[Comparison]:
    bars: dict[tuple[str, str], pd.DataFrame] = {}
    rows = []
    for spec in REGISTRY.values():
        if spec.signed:  # pair strategies need two symbols; see `trader pair`
            continue
        for symbol in symbols:
            key = (symbol, spec.timeframe)
            if key not in bars:
                bars[key] = load_bars(symbol, spec.timeframe, days, source)
            in_sample, holdout = walk_forward(spec, bars[key], split, cost_bps=cost_bps)
            rows.append(Comparison(spec.name, symbol, in_sample, holdout, judge(in_sample, holdout)))
    return sorted(rows, key=lambda row: row.holdout.return_pct, reverse=True)


def print_comparison(rows: list[Comparison], risk_per_trade: float = DEFAULT_RISK_PER_TRADE) -> None:
    print(ROW.format("strategy", "sym", "IS ret%", "HO ret%", "HO b&h%", "trades", "win%", "payoff", "exp%/tr", "PF", "verdict"))
    for row in rows:
        out = row.holdout
        why = "PAPER" if row.verdict.label == "paper" else "pass: " + row.verdict.reasons[0]
        print(
            ROW.format(
                row.strategy, row.symbol, f"{row.in_sample.return_pct:.1f}", f"{out.return_pct:.1f}",
                f"{out.buy_hold_pct:.1f}", out.trades, f"{out.win_rate_pct:.0f}", f"{out.payoff_ratio:.2f}",
                f"{out.expectancy_pct:.3f}", f"{out.profit_factor:.2f}", why,
            )
        )

    candidates = [row for row in rows if row.verdict.label == "paper"]
    print(f"\n{len(candidates)} of {len(rows)} pairs cleared every gate.")
    if not candidates:
        print("No edge found. Nothing to trade.")
        return

    print(f"\nSizing at {risk_per_trade:.1%} of equity risked per trade (smaller of half-Kelly and worst-trade limit):")
    size_row = "{:<24}{:>10}{:>14}{:>14}{:>12}"
    print(size_row.format("candidate", "size", "worst trade%", "worst day%", "HO maxDD%"))
    for row in candidates:
        out = row.holdout
        print(
            size_row.format(
                row.label, f"{position_fraction(out, risk_per_trade):.0%}", f"{out.worst_trade_pct:.2f}",
                f"{out.worst_day_pct:.2f}", f"{out.max_drawdown_pct:.2f}",
            )
        )

    pairs = correlated_pairs({row.label: row.holdout.daily_returns for row in candidates})
    if pairs:
        print("\nSame bet (daily returns correlated). Run one, or split size between them:")
        for first, second, correlation in pairs:
            print(f"  {first}  ~  {second}   corr {correlation:.2f}")
