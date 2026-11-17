# trading-agent

Research and paper-trade US stock strategies on minute/hour bars. Cost to run: $0.

## Use

```bash
uv sync
uv run trader list
uv run trader backtest orb SPY            # Yahoo data, no keys needed
uv run trader backtest sma_cross SPY --days 700
uv run trader compare SPY,QQQ,TSLA --days 700 --cost-bps 2   # every strategy x every symbol, ranked by holdout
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

`proposed -> approved -> backtested -> paper -> retired` (or `rejected`), tracked in `ideas.json`.

```bash
uv run trader ideas list
uv run trader ideas set <id> approved
```

Three scheduled Claude tasks drive it on weekdays: ideas at 7:00 PT, midday report at 9:30 PT,
EOD report at 13:10 PT. Only the owner approves ideas; approved ones get ported, backtested and,
if the verdict is PAPER, deployed.

`touch KILL` blocks new entries (exits still go through). Every decision is logged to `journal.db`.

## Adding a strategy from someone's repo

1. Read the repo's entry/exit rules.
2. Write one function in `src/trader/strategies/<name>.py`: bars in, target position (0..1) per bar out.
   Decorate with `@register(name, source=<repo url>, timeframe=...)` and import it in `strategies/__init__.py`.
3. Add the name to the parametrized tests in `tests/test_strategy.py`. The no-lookahead test catches
   strategies that peek at future bars, the most common reason a public backtest looks good.
4. `uv run trader backtest <name> <symbol>`. Judge on the **holdout** row.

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
| `ideas.py` | idea queue and status transitions |
| `deploy.py` | which strategy runs on which symbol |
| `status.py` | midday/EOD report rendering |
| `journal.py` | SQLite log of decisions and equity |

## Known limits

- Long-only, one strategy per symbol, whole-position entries and exits.
- Stops and targets act on bar closes, not intrabar.
- Yahoo gives ~59 days of minute bars; Alpaca keys give years.
- Backtest fills at next bar open with a flat cost per side. Real fills are worse.
- `live.py` is paper-only by construction and has not been run against a real account yet.
