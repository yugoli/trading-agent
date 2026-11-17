"""Commit to a verdict on each backtest, and spot strategies that are secretly the same bet."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from trader.backtest import BacktestResult

MIN_HOLDOUT_TRADES = 30
MIN_PROFIT_FACTOR = 1.2
SAME_BET_CORRELATION = 0.6
MIN_OVERLAP_DAYS = 20


@dataclass(frozen=True)
class Verdict:
    label: str  # "paper" = worth a forward test on paper, "pass" = no evidence of edge
    reasons: tuple[str, ...]  # gates that failed; empty for "paper"


def judge(in_sample: BacktestResult, holdout: BacktestResult) -> Verdict:
    """A strategy earns a paper slot only if it made money in both halves with real evidence."""
    failed = []
    if in_sample.return_pct <= 0:
        failed.append(f"in-sample return {in_sample.return_pct:.1f}%")
    if holdout.return_pct <= 0:
        failed.append(f"holdout return {holdout.return_pct:.1f}%")
    if holdout.trades < MIN_HOLDOUT_TRADES:
        failed.append(f"only {holdout.trades} holdout trades")
    if holdout.profit_factor < MIN_PROFIT_FACTOR:
        failed.append(f"holdout profit factor {holdout.profit_factor:.2f}")
    if holdout.expectancy_pct <= 0:
        failed.append(f"holdout expectancy {holdout.expectancy_pct:.2f}%")
    return Verdict("pass" if failed else "paper", tuple(failed))


def correlated_pairs(
    daily_returns: dict[str, pd.Series], threshold: float = SAME_BET_CORRELATION
) -> list[tuple[str, str, float]]:
    """Pairs whose daily returns move together: running both is one bet at double size."""
    names = list(daily_returns)
    table = pd.DataFrame(daily_returns).corr(min_periods=MIN_OVERLAP_DAYS)
    pairs = [
        (a, b, float(table.loc[a, b]))
        for i, a in enumerate(names)
        for b in names[i + 1 :]
        if pd.notna(table.loc[a, b]) and table.loc[a, b] >= threshold
    ]
    return sorted(pairs, key=lambda pair: pair[2], reverse=True)
