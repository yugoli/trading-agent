# trading-agent

Autonomous LLM-assisted US equity strategy research and paper-trading engine built around **deterministic risk rails, statistical anti-overfitting validation, and human-in-the-loop deployment**. Cost to run: $0 (Yahoo, FRED, SEC EDGAR, and Alpaca Paper).

## Design principles

- **Agent loop with hard boundaries** — Scheduled LLM workflows ([workflows/](workflows/), [_shared/hard-limits.md](_shared/hard-limits.md)) scout, grade, code, and walk-forward backtest strategy ideas, but can **never** place orders, alter risk limits, or deploy live. Promoting a verified winner to paper trading requires explicit owner approval.
- **Statistical validation against backtest overfitting** — Two-stage verifier ([verifier.py](src/trader/verifier.py)) enforces a persistent trial ledger, Deflated Sharpe Ratio (DSR), 5-fold temporal stability, transaction-cost stress tests, correlation/same-bet detection ([verdict.py](src/trader/verdict.py)), and a fixed locked holdout window.
- **Tamper-evident risk & execution rails** — Core limits in `config/rails.json` (position caps, daily loss, drawdown kill switch, paper-only account prefix check) are SHA-256 hash-locked ([rails.py](src/trader/rails.py)) and paired with a FRED/VIX macro crash overlay ([crash_monitor.py](src/trader/crash_monitor.py)) and realized fill slippage reconciliation ([slippage.py](src/trader/slippage.py)).
- **Reproducible, local-first ops** — Pure Python (`uv`), SQLite decision/equity journal, zero-dependency stdlib HTTP cockpit, and macOS `launchd` jobs.

```text
  LLM Research Loop (workflows/ideas 01-04)            Deterministic Execution (live.py)
  ┌─────────────────────────────────────────┐          ┌──────────────────────────────────┐
  │ Scout -> Grade (Rubric) -> Auto-Port    │  Owner   │ Alpaca Stream -> Strategy Signal │
  │   -> Causality & pytest                 │ Approval │   -> SHA-256 Risk Rails & Sizing │
  │   -> Verifier (DSR, 5-fold, Holdout)    │ ───────> │   -> Macro Crash Overlay         │
  │   -> Email/Dashboard PAPER Winners      │   Gate   │   -> Paper Orders + SQLite Log   │
  └─────────────────────────────────────────┘          └──────────────────────────────────┘
                                                                       │
                                                       Slippage Audit + Midday/EOD Reports
```

## Quick start

```bash
uv sync
uv run trader list
uv run trader backtest orb SPY            # Yahoo data, no keys needed
uv run trader backtest sma_cross SPY --days 700
uv run trader compare SPY,QQQ,TSLA --days 700 --cost-bps 2   # every strategy x every symbol, ranked by holdout
uv run trader verify rsi2_swing QQQ --days 2500 --cost-bps 2 # two-stage verifier: DSR, trial ledger, folds, locked holdout
uv run trader pair orb_pair TQQQ SQQQ                       # signed strategy on a long/inverse pair, 2 and 5 bps, charts
uv run trader slippage --reconcile                          # audit actual Alpaca paper fills vs backtest assumptions
uv run trader gate run orb TSLA                                # overfit gate: PBO, reality check, DSR, drawdown, plateau, one holdout look
uv run trader gate retro                                       # gate deployed sleeves + December compare-clearers
uv run trader rails check                                   # verify SHA-256 lock on config/rails.json
uv run trader regime --refresh                              # refresh FRED + Yahoo macro/credit crash monitor overlay
uv run trader condor backtest                               # 5-yr modeled weekly QQQ iron condor backtest (RV<=VXN)
uv run trader condor plan --log-shadow                      # live Alpaca L3 QQQ condor quotes vs BS model credit
uv run trader wheel backtest                                # modeled small-cap/BDC options wheel vs buy & hold (also: scan, plan, ledger)
uv run trader portfolio                                     # sleeve correlation, weighting comparison, marginal Sharpe
uv run trader forward --reconcile                           # paper scoreboard: live + retired sleeves, fill rate, slippage
uv run trader forward --with-replay                         # adds backtest stretch percentile and replay-vs-live signal parity
uv run trader context brief                                 # compact brief for research runs: deployments, trials, catalysts, rejects
uv run trader cef refresh                                   # cache 10-yr Yahoo CEF prices + X<SYM>X NAV discounts
uv run trader cef scan                                      # rank 17-fund @cef universe by 252d discount z-score
uv run trader feeds refresh                                 # cache Cboe VIX term + CFTC TFF history CSVs for strategies
uv run trader feeds vix                                     # Cboe VIX9D/VIX/VIX3M/VIX6M/VVIX term structure
uv run trader feeds cftc                                    # CFTC TFF Leveraged Funds futures positioning
uv run trader feeds skew --symbols SPY,QQQ                  # 30d 25-delta option skew & top OI strikes
uv run trader feeds form4                                   # SEC EDGAR Form 4 open-market insider cluster buys
uv run trader feeds short-vol --symbols @core               # FINRA Reg SHO daily short-sale volume z-scores
uv run trader feeds 13f                                     # quarterly SEC 13F-HR multi-fund consensus adds/cuts
uv run pytest --cov
```

Paper trading needs free Alpaca paper keys: `cp .env.example .env`, fill in keys, then

```bash
uv run trader deploy add orb TSLA --size 0.47   # one strategy per symbol; size from `compare`
uv run trader paper                             # runs every deployment on one data stream
uv run trader report midday                     # or eod
```

## Always-on runner & dashboard

The plists in `ops/` run a live checkout at `~/srv/trading-agent` and log to `~/data/trading-agent/logs/` (`logs/` in the live checkout is a symlink to it).
Before installing one in `~/Library/LaunchAgents/`, replace `/Users/<USER>` with your home directory, and change those two paths if your layout differs.

A user LaunchAgent (`ops/com.trading-agent.paper.plist`) starts
`trader paper` at login and restarts it if it exits. Output goes to `logs/paper.log`.
A second LaunchAgent (`ops/com.trading-agent.dashboard.plist`) serves the local/VPN web cockpit on port `8787`
(`uv run trader dashboard --host 0.0.0.0 --port 8787`).
Scheduled LaunchAgents: `ops/com.trading-agent.regime.plist` (weekdays 6:15 PT, refreshes `data/crash_monitor.json` -> `logs/regime.log`) and `ops/com.trading-agent.condor-shadow.plist` (Fridays 12:40 PT / 15:40 ET, logs QQQ iron condor BS model vs live Alpaca L3 mid -> `logs/condor-shadow.log`).
Claude tasks: `ops/com.trading-agent.{ideas-daily,midday-report,eod-report,ideas-evening}.plist` (weekdays 7:00, 9:30, 13:10 and 18:30 PT) call a local wrapper script that is not part of this repo.

```bash
launchctl kickstart -k gui/$(id -u)/com.trading-agent.paper       # restart paper runner
launchctl kickstart -k gui/$(id -u)/com.trading-agent.dashboard   # restart dashboard
launchctl bootout gui/$(id -u)/com.trading-agent.paper            # stop and unload
```

## Idea workflow

```
graded -> proposed (top 10 scoring 60+) -> backtested (PAPER winners) -> approved -> paper -> retired
       -> shelved  (unshelveable)          -> rejected (PASS on backtest or owner rejected)
```

Tracked in `ideas.json`. Every idea is graded 0-5 on five criteria (edge, evidence, testability, asymmetry,
novelty); the weighted total is a score out of 100. The rubric: [_shared/grading-rubric.md](_shared/grading-rubric.md).

`trader ideas promote` proposes up to `--top 10` ideas scoring 60+, shelves the rest, and draws two charts in
`reports/ideas/`. The daily scheduled run automatically ports and walk-forward backtests every promoted idea
(single-symbol and pooled basket verdicts across `@core` / target symbols) and emails only verified PAPER
winners for owner approval before deployment.

```bash
uv run trader ideas list                      # ranked, with scores
uv run trader ideas add ... --grades "edge=4,evidence=3,testability=5,asymmetry=2,novelty=4" --rationale "..."
uv run trader ideas promote --date 2026-11-17 --top 10
uv run trader ideas unshelve --min-score 60   # return high-scoring shelved ideas to graded
uv run trader compare @expanded --strategy orb --days 700 --cost-bps 2
uv run trader chart orb TSLA                  # equity curve vs buy & hold, holdout shaded
uv run trader catalysts scan --symbols @expanded --hours 36   # Alpaca News + SEC EDGAR + Polymarket/Kalshi
uv run trader catalysts list --status proposed                # Track B tactical breaking-event sleeve
uv run python scripts/build_events.py --all-feeds             # enrich data/events.csv with EDGAR/news/analysts
```

Three scheduled Claude tasks drive it on weekdays: autonomous research at 7:00 PT (plus evening 18:30 PT), midday report at 9:30 PT,
EOD report at 13:10 PT. Only the owner approves deployments to paper trading. Each step's instructions live in
`workflows/`; start at [AGENTS.md](AGENTS.md). Adding a strategy by hand follows [03_port-backtest](workflows/ideas/03_port-backtest/CONTEXT.md).

## Pair strategies

A strategy registered with `signed=True` outputs a target in [-1, 1] computed on the long ETF's bars:
+ holds the long ETF (e.g. `TSLA`, `QQQ`, `TQQQ`), - holds the inverse ETF (e.g. `TSLQ`, `PSQ`, `SQQQ`), never both.
`trader pair` backtests it (`pair.py`); deploy with `trader deploy add <strategy> <long_sym> --short-symbol <inverse_sym> --size <frac>`.

## PM discipline

How each principle is enforced in code: [_shared/pm-discipline.md](_shared/pm-discipline.md).

## Layout

| File | Role |
|---|---|
| `strategy.py` | strategy contract + registry |
| `strategies/` | one file per strategy |
| `bars.py` | bar validation, 1m -> N-minute aggregation |
| `data.py` | historical bars (Alpaca if keys, else Yahoo) |
| `backtest.py` | backtesting.py adapter, walk-forward + fixed-date locked split |
| `verifier.py` | Deflated Sharpe, trial ledger, 5-fold stability, cost stress, locked holdout |
| `risk.py` | deterministic risk gate and order planning |
| `rails.py` | SHA-256 hash-locked risk rails (`config/rails.json`) + paper/live account guard |
| `crash_monitor.py` | FRED credit spreads + VIX/VIX3M + breadth + CFTC/macro overlay (NORMAL/ELEVATED/HIGH) |
| `market_feeds.py` | zero-key official feeds: Cboe VIX term, option skew/OI, CFTC TFF, Form 4, FINRA short vol, 13F |
| `options_condor.py` | weekly QQQ iron condor BS pricer, RV<=VXN & term filter, backtest & Alpaca L3 quote/ledger |
| `options_wheel.py` | small-cap/BDC options wheel: modeled backtest, live scan, read-only Alpaca plan, shadow ledger |
| `zero_dte_shadow.py` | read-only 0DTE credit spread shadow runner (SPXW / SPY) |
| `cef.py` | closed-end fund (CEF) Yahoo NAV discount cache (`@cef`, 17 liquid funds) & scanner |
| `overfit_gate.py` | last check before PAPER: locked 30% holdout, CSCV PBO, reality check, worst-case DSR, drawdown reshuffle, plateau (`config/overfit_gate.json`) |
| `overfit_variants.py` | parameter neighbourhood per strategy; a strategy needs an entry here before it can be gated |
| `microstructure.py` | spread, Amihud, 5m vol and volume gauges per decision bar; `config/microstructure.json` mode `observe` (log only) or `enforce` |
| `slippage.py` | realized paper fill slippage audit + Alpaca order reconciliation |
| `forward.py` | paper scoreboard: live + retired sleeves, fill rate, backtest stretch, replay parity |
| `portfolio.py` | sleeve correlation, weighting comparison, leave-one-out marginal Sharpe |
| `context.py` | compact context brief for scout/research runs |
| `vol_model.py` | causal volatility forecast (HAR-RV + jumps, downside, VIX term) vs 30-day implied volatility |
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

## Disclaimer & License

Research and paper-trading software only — not financial advice. Licensed under the [MIT License](LICENSE).
