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
| Outlier-day concentration | `verifier.ex_top_days`: dev must stay positive without its top 10 days |
| Execution-delay robustness | `verifier` 1-bar delay stress: edge cannot vanish with a 1-bar fill delay |
| Timing vs drift control | `verifier.random_entry_control` + `mcpt_test`: must beat random same-time-of-day entries |
| Clustered draws & effective bets | `verdict.judge_pooled` requires >=15 distinct entry dates; `portfolio.effective_bets` measures true independent bets |
| Bugs look like edges | audit any suspiciously strong result first: cross-timeframe join lookahead, within-day demeaning/ranking (`groupby(day)`), time-of-day disguised as vol/profile gate, missing-day stale quotes (`backtest.py` filters trades spanning missing NYSE days), unadjusted splits/dividends, survivorship bias on `@smallcap`/`@bdc`/`@cef`, or intrabar stop/limit cheats (never bypass close-to-next-open `_FollowTarget`) |
| No post-hoc filter/exit rescue | filters, gates, sizing dials, ML price-bar classifiers, and exit tweaks almost never rescue a dead base entry (Strategy Ledger: 0/57 gates, 0/19 exits, 0/5 sizing dials, 0/5 ML models) |
| Limit-order adverse selection | `slippage.py` + `journal.db` track canceled/expired limit orders and `missed_move_bps` alongside filled slippage |
| Honest forward scoreboard | `uv run trader forward --reconcile --with-replay` includes retired/removed sleeves alongside live deployments, backtest stretch percentile, `years_to_t2`, and replay-vs-live signal parity |

`touch KILL` blocks new entries (exits still go through). Every decision is logged to `journal.db`.
