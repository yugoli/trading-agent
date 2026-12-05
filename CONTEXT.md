# trading-agent pipelines

Two pipelines share one factory (`_shared/`) and one code base. [hard-limits.md](_shared/hard-limits.md) applies to every step.

## Ideas: weekdays, autonomous scout-to-backtest, owner approves PAPER winners

| Step | Job | Lands in | Check |
|---|---|---|---|
| [01_scout](workflows/ideas/01_scout/CONTEXT.md) | find 12+ new candidates and the event calendar | `reports/ideas/<date>/candidates.md` | checklist, `check-01.md` |
| [02_grade-promote](workflows/ideas/02_grade-promote/CONTEXT.md) | grade every candidate, promote top 10 scoring 60+ | `ideas.json`, `reports/ideas/<date>-*.png` | `promote` output, `check-02.md` |
| [03_port-backtest](workflows/ideas/03_port-backtest/CONTEXT.md) | auto-code each proposed idea, test causality, backtest & chart | `src/trader/strategies/`, `reports/charts/` | pytest + verdict, `check-03.md` |
| [04_present-winners](workflows/ideas/04_present-winners/CONTEXT.md) | email verified PAPER winners (equity curves + stats) | `ideas_charts/<id>.png`, email | **owner replies with approvals** |
| [05_deploy](workflows/ideas/05_deploy/CONTEXT.md) | paper-deploy owner-approved PAPER winners, restart runner | `deployments.json` | `logs/paper.log`, `check-05.md` |

Idea statuses, enforced by `src/trader/ideas.py`:
`graded -> proposed | shelved`, `shelved -> graded` (via `unshelve`), `proposed -> backtested | approved | rejected`, `approved -> backtested | rejected`, `backtested -> approved | paper | rejected`, `paper -> retired`.

The scheduled run executes 01-04 automatically and stops before 05. Step 05 runs only when the owner replies approving `backtested` PAPER winners.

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
