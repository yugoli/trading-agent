# midday - status of every paper strategy at midday

One job: report live positions, P&L, trades executed today, and exact trigger levels for flat/watching strategies at midday, in chat and by email. Read-only.

## Inputs
- Reference (every run): `_shared/runner-health.md`
- Reference (every run): `_shared/email-format.md`
- Reference (every run): `_shared/hard-limits.md`

Do NOT load: source code, `ideas.json`, earlier reports.

## Process
1. Run `uv run trader report midday`. It prints a structured Markdown report (Summary, Account & P&L, `1. Live Open Positions`, `2. Trades Executed Today`, `3. Watching — Not In Trade (Waiting For Entry Level)`, and `4. Feed Health` if any issues) and saves it under `reports/`. If it fails, report the exact error and skip to step 4.
2. Run the runner health checks in `_shared/runner-health.md`.
3. Final message, terse and scannable:
   - **TL;DR box**: live position count + open unrealized P&L, today's P&L ($ and %), equity, trades executed today
   - The report's sections (`1. Live Open Positions`, `2. Trades Executed Today`, `3. Watching — Not In Trade`) as clean HTML tables in email
   - **Needs attention** (real issues only, or "None")
4. Email the same content per `_shared/email-format.md`.

## Outputs
- `reports/<date>-midday.md` (written by the command)
- the chat message and the midday email

## Check
A person: the owner reads the email.
