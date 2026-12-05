# trading-agent pipelines

Two pipelines share one factory (`_shared/`) and one code base. [hard-limits.md](_shared/hard-limits.md) applies to every step.

## Ideas: weekdays, one run per day, owner approval in the middle

| Step | Job | Lands in | Check |
|---|---|---|---|
| [01_scout](workflows/ideas/01_scout/CONTEXT.md) | find 8+ new candidates and the event calendar | `reports/ideas/<date>/candidates.md` | checklist, `check-01.md` |
| [02_grade-promote](workflows/ideas/02_grade-promote/CONTEXT.md) | grade every candidate, let the tool pick the top 3 | `ideas.json`, `reports/ideas/<date>-*.png` | `promote` output, `check-02.md` |
| [03_present](workflows/ideas/03_present/CONTEXT.md) | rule graphics, message, email | `ideas_charts/<id>.png`, email | **owner replies with approvals** |
| [04_port-backtest](workflows/ideas/04_port-backtest/CONTEXT.md) | code each approved idea, test, backtest, chart | `src/trader/strategies/`, `reports/charts/` | pytest + verdict, `check-04.md` |
| [05_deploy](workflows/ideas/05_deploy/CONTEXT.md) | paper-deploy PAPER verdicts, restart runner | `deployments.json` | `logs/paper.log`, `check-05.md` |

Idea statuses, enforced by `src/trader/ideas.py`:
`graded -> proposed | shelved`, `proposed -> approved | rejected`, `approved -> backtested | rejected`, `backtested -> paper | rejected`, `paper -> retired`.

The scheduled run does 01-03 and stops. Steps 04-05 run only when the owner replies with ids.

## Reports: weekdays, read-only

| Step | Lands in | Check |
|---|---|---|
| [midday](workflows/reports/midday/CONTEXT.md) | `reports/<date>-midday.md`, email | owner reads the email |
| [eod](workflows/reports/eod/CONTEXT.md) | `reports/<date>-eod.md`, email | owner reads the email |

## Status, from disk only

- Ideas by stage: `uv run trader ideas list --status <status>`
- Today's idea run: what exists in `reports/ideas/<date>/` and the first line of each `check-NN.md`
- What is trading: `uv run trader deploy list`; runner up if `pgrep -f "bin/trader paper"` prints a pid
- Last reports: newest `reports/*-midday.md` and `reports/*-eod.md`
- Scheduled-run transcripts: `logs/task-<task>.log`
