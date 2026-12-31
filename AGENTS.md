# trading-agent

Research and paper-trade US stock strategies on minute/hour bars. What leaves: graded ideas and status reports emailed to the owner, and approved strategies running on the Alpaca paper account.

Shape: an umbrella over two pipelines (ideas, reports) on top of a Python package. Run every command from this folder with `uv run`. Paths in contracts are relative to this folder.

## Where things live

| Path | What it holds |
|---|---|
| [CONTEXT.md](CONTEXT.md) | both pipelines on one screen, and how to read status from disk |
| [REJECTED.md](REJECTED.md) | graveyard of all rejected ideas (pipeline + ad-hoc), auto-synced from `ideas.json` |
| `workflows/ideas/` | idea pipeline, steps 01-05 |
| `workflows/reports/` | midday and end-of-day reports |
| `_shared/` | rules that hold on every run; [hard-limits.md](_shared/hard-limits.md) applies to everything |
| `_tools/` | `links.py` (checks links and input paths), `make_charts.py` (rule-graphic starter) |
| `src/trader/`, `tests/` | the code; [README.md](README.md) is the human guide to it |
| `scripts/`, `ops/` | event-calendar builder; LaunchAgent plists, set to run from `~/srv/trading-agent` (paper runner, dashboard, morning and evening idea runs, midday and end-of-day reports, weekday 6:15 PT regime refresh `com.trading-agent.regime`, Friday 12:40 PT / 15:40 ET shadow condor `com.trading-agent.condor-shadow`) |
| `src/trader/dashboard.py` | web dashboard on port `8787` (`com.trading-agent.dashboard`): status, positions, ideas; POSTs for kill switch, reject, paper-deploy (loopback + tailnet only; LAN is read-only) |
| `src/trader/sessions.py` | US session model: `rth`, `extended`, `23x5` (overnight 21:00-04:00 ET, maintenance 20:00-21:00 ET) |

## Route by task

| If | Go to |
|---|---|
| morning idea run (scheduled, weekday 7:00 PT; intraday + `23x5` overnight + ETF pairs; ids `<date>-am-<x>`) | [01_scout](workflows/ideas/01_scout/CONTEXT.md), then 02, 03 (auto-backtest), 04 (present PAPER winners); stop before 05 |
| evening idea run (scheduled, weekday 18:30 PT; `1d` swing / mean-reversion / event flow; ids `<date>-pm-<x>`) | same steps 01-04; stop before 05 |
| the owner approved backtested idea ids (email reply or dashboard Deploy) | [05_deploy](workflows/ideas/05_deploy/CONTEXT.md) |
| midday report (9:30 PT) | [midday](workflows/reports/midday/CONTEXT.md) |
| end-of-day report (13:10 PT) | [eod](workflows/reports/eod/CONTEXT.md) |
| asked for status | [CONTEXT.md](CONTEXT.md), Status section |
| ad-hoc strategy test | check [REJECTED.md](REJECTED.md) / `uv run trader ideas check` first; log any reject via `uv run trader ideas log-reject` |
| changing code | [README.md](README.md) Layout table, then `uv run pytest` |

## Deliberate breaks from ICM defaults

- **Run artifacts stay at fixed paths, not in `output/` folders.** The code, the always-on runner and the LaunchAgents read and write `ideas.json`, `deployments.json`, `journal.db`, `reports/`, `logs/`, `data/events.csv` and `ideas_charts/` by those paths. Each contract names where its output lands.
- **Step checks are files named `check-NN.md`**, not `check.md`, because several steps share one per-run folder, `reports/ideas/<date>/`.

## The one rule

Nothing moves to the next step until the last one's check passes. A `fail` stops the run and is reported as-is.
