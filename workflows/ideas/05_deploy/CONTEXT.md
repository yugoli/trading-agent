# 05_deploy - paper-trade PAPER verdicts

One job: put each PAPER strategy on the paper runner, and report the results.

## Inputs
- Working (this run): `reports/ideas/<date>/check-04.md` (must start with `pass`; lists the PAPER pairs)
- Working (this run): the sizing table printed by step 04's `compare`
- Working (this run): output of `uv run trader deploy list`
- Reference (every run): `_shared/email-format.md`
- Reference (every run): `_shared/hard-limits.md`

Do NOT load: strategy source, past reports, `.env`.

## Process
1. If `check-04.md` is missing or not `pass`, stop and report step 04's results.
2. For each PAPER pair whose symbol has nothing deployed:
   - `uv run trader deploy add <strategy> <symbol> --size <fraction from the sizing table>`
   - `uv run trader ideas set <id> paper`

   Skip a symbol that is already deployed and say so.
3. Restart the runner so it picks up the deployments: `launchctl kickstart -k gui/$(id -u)/com.trading-agent.paper`
4. Report results with the numbers, including failures, and the step 04 chart paths. Email the same content, charts inline, per `_shared/email-format.md`.

## Outputs
- new rows in `deployments.json`; idea status `paper`
- the results message and email

## Check
A script check: `tail -3 logs/paper.log` must show the new symbol in the 'subscribed to bars' line. The agent writes `reports/ideas/<date>/check-05.md`, first line `pass` or `fail: <the log lines>`.
