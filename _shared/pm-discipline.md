# PM discipline - where each principle is enforced in code

Ported from the hedge-fund-manager skill.

| Principle | Where it lives |
|---|---|
| Variant perception or nothing | `register(..., edge=...)` is mandatory; `trader list` prints each edge |
| Asymmetry over accuracy | backtests report payoff ratio, expectancy per trade, profit factor |
| Verdict must commit | `verdict.judge`: PAPER only if profitable in both halves, 30+ holdout trades, PF >= 1.2 |
| Loss-based sizing, half-Kelly | `sizing.position_fraction`; pass the result to `trader paper --size` |
| Correlation tax | `verdict.correlated_pairs` flags candidates that are the same bet |
| Invalidation before initiation | `MAX_DRAWDOWN_USD`: fall from peak equity blocks all new entries |
| Drawdown stress | worst trade, worst day and max drawdown shown for every candidate |

`touch KILL` blocks new entries (exits still go through). Every decision is logged to `journal.db`.
