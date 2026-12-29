"""Commit to a verdict on each backtest, and spot strategies that are secretly the same bet."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from trader.backtest import BacktestResult

MIN_HOLDOUT_TRADES = 30
MIN_POOLED_ENTRY_DATES = 15
MIN_PROFIT_FACTOR = 1.2
MIN_POOLED_PROFITABLE_SHARE = 0.5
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


def judge_pooled(pairs: Sequence[tuple[BacktestResult, BacktestResult]]) -> Verdict:
    """Evaluate a strategy across a basket of symbols using pooled trade evidence.

    Low-frequency event/calendar strategies often have fewer than 30 holdout trades on any
    single ticker, so pooling trade counts across their target basket tests whether the
    mechanism works broadly without letting one lucky outlier carry the group.
    """
    if not pairs:
        return Verdict("pass", ("no symbols evaluated",))
    in_samples = [ins for ins, _ in pairs]
    holdouts = [ho for _, ho in pairs]
    mean_is = sum(r.return_pct for r in in_samples) / len(in_samples)
    mean_ho = sum(r.return_pct for r in holdouts) / len(holdouts)
    total_trades = sum(r.trades for r in holdouts)
    profitable_share = sum(1 for r in holdouts if r.return_pct > 0) / len(holdouts)

    if total_trades > 0:
        weighted_exp = sum(r.expectancy_pct * r.trades for r in holdouts) / total_trades
        gross_win = sum((r.win_rate_pct / 100.0) * r.trades * r.avg_win_pct for r in holdouts)
        gross_loss = sum((1.0 - r.win_rate_pct / 100.0) * r.trades * r.avg_loss_pct for r in holdouts)
        pooled_pf = gross_win / gross_loss if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
    else:
        weighted_exp = 0.0
        pooled_pf = 0.0

    failed = []
    if mean_is <= 0:
        failed.append(f"pooled in-sample mean return {mean_is:.1f}%")
    if mean_ho <= 0:
        failed.append(f"pooled holdout mean return {mean_ho:.1f}%")
    if total_trades < MIN_HOLDOUT_TRADES:
        failed.append(f"only {total_trades} pooled holdout trades")
    has_complete_dates = any(r.entry_dates for r in holdouts) and all(
        len(r.entry_dates) == r.trades for r in holdouts if r.trades > 0
    )
    if has_complete_dates:
        distinct_dates = len({d for r in holdouts for d in r.entry_dates})
        if distinct_dates < MIN_POOLED_ENTRY_DATES:
            failed.append(f"only {distinct_dates} distinct pooled entry dates (< {MIN_POOLED_ENTRY_DATES})")
    if pooled_pf < MIN_PROFIT_FACTOR:
        failed.append(f"pooled holdout profit factor {pooled_pf:.2f}")
    if weighted_exp <= 0:
        failed.append(f"pooled holdout expectancy {weighted_exp:.2f}%")
    if profitable_share < MIN_POOLED_PROFITABLE_SHARE:
        failed.append(f"only {profitable_share:.0%} of symbols profitable in holdout")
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
