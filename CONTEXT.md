# trading-agent pipelines

Two pipelines share one factory (`_shared/`) and one code base. [hard-limits.md](_shared/hard-limits.md) applies to every step.

## Ideas: weekdays 2x, autonomous scout-to-backtest, owner approves PAPER winners

Two scheduled runs (LaunchAgents → `~/.claude/scheduled-tasks/run-trading-task.sh`): `trading-ideas-daily` 7:00 PT (intraday, `23x5` overnight, ETF pairs; ids `<date>-am-<x>`) and `trading-ideas-evening` 18:30 PT (`1d` swing, mean-reversion, calendar/event flow; ids `<date>-pm-<x>`).

| Step | Job | Lands in | Check |
|---|---|---|---|
| [01_scout](workflows/ideas/01_scout/CONTEXT.md) | find 12+ new candidates and the event calendar | `reports/ideas/<date>/candidates.md` | checklist, `check-01.md` |
| [02_grade-promote](workflows/ideas/02_grade-promote/CONTEXT.md) | grade every candidate, promote top 10 scoring 60+ | `ideas.json`, `reports/ideas/<date>-*.png` | `promote` output, `check-02.md` |
| [03_port-backtest](workflows/ideas/03_port-backtest/CONTEXT.md) | auto-code each proposed idea, test causality, backtest & chart | `src/trader/strategies/`, `reports/charts/` | pytest + verdict, `check-03.md` |
| [04_present-winners](workflows/ideas/04_present-winners/CONTEXT.md) | email verified PAPER winners (equity curves + stats) | `ideas_charts/<id>.png`, email | **owner replies with approvals** |
| [05_deploy](workflows/ideas/05_deploy/CONTEXT.md) | paper-deploy owner-approved PAPER winners, restart runner | `deployments.json` | `logs/paper.log`, `check-05.md` |

Idea statuses, enforced by `src/trader/ideas.py`:
`graded -> proposed | shelved`, `shelved -> graded` (via `unshelve`), `proposed -> backtested | approved | rejected`, `approved -> backtested | rejected`, `backtested -> approved | paper | rejected`, `paper -> retired`.

Each scheduled run executes 01-04 automatically and stops before 05. Step 05 runs only when the owner approves `backtested` PAPER winners, by email reply or the dashboard's Deploy button.

## Sessions

Strategies declare a session (`rth`, `extended`, `23x5`; `src/trader/sessions.py`). `23x5` = US overnight equities (21:00-04:00 ET Sun-Thu, live since 2026-12-06). Extended/overnight orders are limit-only with a ±30 bps collar and require Alpaca `overnight_tradable`. Backtest with `--session` and `--feed overnight|boats` as needed.

## Dashboard

`uv run trader dashboard --host 0.0.0.0 --port 8787`; always on via `com.trading-agent.dashboard` (`ops/`), reachable on LAN/VPN port `8787`. Shows account, positions, pending orders, ideas, log health. Write actions: kill switch (`KILL` file), reject idea, paper-deploy idea.

## Reports: weekdays, read-only

| Step | Lands in | Check |
|---|---|---|
| [midday](workflows/reports/midday/CONTEXT.md) | `reports/<date>-midday.md`, email | owner reads the email |
| [eod](workflows/reports/eod/CONTEXT.md) | `reports/<date>-eod.md`, email | owner reads the email |

## Status, from disk only

- Ideas by stage: `uv run trader ideas list --status <status>`
- Today's idea run: what exists in `reports/ideas/<date>/` and the first line of each `check-NN.md`
- What is trading: `uv run trader deploy list`; runner up if `pgrep -f "bin/trader paper"` prints a pid
- Forward scoreboard (live + retired sleeves, fill rate, backtest stretch, replay parity): `uv run trader forward --reconcile --with-replay`
- Last reports: newest `reports/*-midday.md` and `reports/*-eod.md`
- Scheduled-run transcripts: `logs/task-<task>.log`
- Dashboard: `http://localhost:8787` (log `logs/dashboard.log`)
