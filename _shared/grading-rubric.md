# Grading rubric - how every idea is scored

Each criterion is a whole number 0-5. The weighted total is a score out of 100; `trader ideas promote` proposes at most the top 3 scoring 60+ and shelves the rest. The weights live in code (`src/trader/ideas.py`); this file is the meaning of each grade.

Grade each idea on its own merits before comparing them. Never nudge grades to change the ranking or to clear 60.

| Criterion | Weight | 0 | 3 | 5 |
|---|---|---|---|---|
| edge | 5 | no reason given | plausible mechanism, loser on the other side is vague | specific mechanism, named counterparty forced or biased to lose, stated condition that breaks it |
| evidence | 5 | no results | 2 = in-sample backtest only; 4 = out-of-sample or walk-forward published | independent replication, or the author reports failures honestly |
| testability | 4 | discretionary | mechanical but needs data or bar sizes we lack, or heavy simplification | fully mechanical on free 5m-1h bars, long-only, no extra data |
| asymmetry | 3 | no defined exit | defined stop and target near 1:1 | defined invalidation, wins designed to be 2x+ losses |
| novelty | 3 | duplicate of a strategy in `trader list` or an idea already in the queue | same family, different trigger | a bet uncorrelated with everything tested so far |

## What qualifies as a candidate at all

US stocks or ETFs; minute-to-daily (`1m`, `5m`, `15m`, `30m`, `1h`, `1d`) bars; regular (`rth`: 9:30-16:00 ET), extended (`4:00-20:00 ET`), or `23x5` overnight sessions (21:00-20:00 ET, daily maintenance pause 20:00-21:00 ET); explicit mechanical entry and exit rules; expressible as long-only `0..1` or signed long/inverse ETF pair `-1..1` after each completed bar; no options, futures, crypto, order-book or paid data. Overnight `23x5` candidates must survive 10-15 bps/side cost stress tests (limit orders only outside RTH).
