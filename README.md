# trading-agent

Research and paper-trade US stock strategies on minute/hour bars. Cost to run: $0.

## Use

```bash
uv sync
uv run trader list
uv run trader backtest orb SPY            # Yahoo data, no keys needed
uv run trader backtest sma_cross SPY --days 700
uv run trader compare SPY,QQQ,TSLA --days 700 --cost-bps 2   # every strategy x every symbol, ranked by holdout
uv run trader pair orb_pair TQQQ SQQQ                       # signed strategy on a long/inverse pair, 2 and 5 bps, charts
uv run pytest --cov
```

Paper trading needs free Alpaca paper keys: `cp .env.example .env`, fill in keys, then

```bash
uv run trader deploy add orb TSLA --size 0.47   # one strategy per symbol; size from `compare`
uv run trader paper                             # runs every deployment on one data stream
uv run trader report midday                     # or eod
```

## Always-on runner

A user LaunchAgent (`ops/com.trading-agent.paper.plist`, installed in `~/Library/LaunchAgents/`) starts
`trader paper` at login and restarts it if it exits. Output goes to `logs/paper.log`.

```bash
launchctl kickstart -k gui/$(id -u)/com.trading-agent.paper   # restart, e.g. after `deploy add`
launchctl bootout gui/$(id -u)/com.trading-agent.paper        # stop and unload
```

## Idea workflow

```
graded -> proposed (top 3 of the pool) -> approved -> backtested -> paper -> retired
       -> shelved  (did not make the cut)      any owner-facing stage -> rejected
```

Tracked in `ideas.json`. Every idea is graded 0-5 on five criteria; the weighted total is a score out of 100.

| Criterion | Weight | 5 means |
|---|---|---|
| edge | 5 | specific mechanism, named loser on the other side, stated break condition |
| evidence | 5 | independent replication, or author reports failures honestly |
| testability | 4 | fully mechanical on free 5m-1h bars, long-only, no extra data |
| asymmetry | 3 | defined invalidation, wins designed to be 2x+ losses |
| novelty | 3 | a bet uncorrelated with everything tested so far |

`trader ideas promote` proposes at most the top 3 scoring 60+, shelves the rest, and draws two charts in
`reports/ideas/`: the pool ranking and a scorecard per promoted idea. Fewer than 3 is normal on a thin day.

```bash
uv run trader ideas list                      # ranked, with scores
uv run trader ideas add ... --grades "edge=4,evidence=3,testability=5,asymmetry=2,novelty=4" --rationale "..."
uv run trader ideas promote --date 2026-11-17
uv run trader ideas set <id> approved
uv run trader chart orb TSLA                  # equity curve vs buy & hold, holdout shaded
```

Three scheduled Claude tasks drive it on weekdays: ideas at 7:00 PT, midday report at 9:30 PT,
EOD report at 13:10 PT. Only the owner approves ideas; approved ones get ported, backtested, charted and,
if the verdict is PAPER, deployed.

## Pair strategies

A strategy registered with `signed=True` outputs a target in [-1, 1] computed on the long ETF's bars:
+ holds the long ETF (TQQQ), - holds the inverse ETF (SQQQ), never both. `trader pair` backtests it
(`pair.py`); `compare` skips it and `deploy` refuses it until the paper runner can trade a pair.

## PM discipline (ported from the hedge-fund-manager skill)

| Principle | Where it lives |
|---|---|
| Variant perception or nothing | `register(..., edge=...)` is mandatory; `trader list` prints each edge |
| Asymmetry over accuracy | backtests report payoff ratio, expectancy per trade, profit factor |
| Verdict must commit | `verdict.judge`: PAPER only if profitable in both halves, 30+ holdout trades, PF >= 1.2 |
| Loss-based sizing, half-Kelly | `sizing.position_fraction`; pass the result to `trader paper --size` |
| Correlation tax | `verdict.correlated_pairs` flags candidates that are the same bet |
| Invalidation before initiation | `MAX_DRAWDOWN_USD`: fall from peak equity blocks all new entries |
| Drawdown stress | worst trade, worst day and max drawdown shown for every candidate |

## Layout

| File | Role |
|---|---|
| `strategy.py` | strategy contract + registry |
| `strategies/` | one file per strategy |
| `bars.py` | bar validation, 1m -> N-minute aggregation |
| `data.py` | historical bars (Alpaca if keys, else Yahoo) |
| `backtest.py` | backtesting.py adapter, walk-forward split |
| `risk.py` | deterministic risk gate and order planning |
| `sizing.py` | half-Kelly and risk-based position size |
| `verdict.py` | paper/pass gates, same-bet detection |
| `report.py` | multi-symbol comparison table |
| `live.py` | Alpaca stream -> strategies -> risk -> paper orders; report data gathering |
| `ideas.py` | idea queue, grading rubric, top-3 promotion |
| `charts.py` | PNG charts: idea ranking, scorecards, equity curves |
| `deploy.py` | which strategy runs on which symbol |
| `status.py` | midday/EOD report rendering |
| `journal.py` | SQLite log of decisions and equity |

## Known limits

- Long-only, one strategy per symbol, whole-position entries and exits.
- Stops and targets act on bar closes, not intrabar.
- Yahoo gives ~59 days of minute bars; Alpaca keys give years. Both loaders return split- and dividend-adjusted prices.
- Backtest fills at next bar open with a flat cost per side. Real fills are worse.
- `live.py` is paper-only by construction and has not been run against a real account yet.
