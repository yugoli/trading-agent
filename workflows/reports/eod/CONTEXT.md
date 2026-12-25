# eod - end-of-day status, orders and idea queue

One job: report live positions, P&L, trades executed today, exact trigger levels for flat strategies, and the idea queue in plain English, in chat and by email. Read-only.

## Inputs
- Working (this run): `journal.db` (query in step 2 only)
- Reference (every run): `_shared/runner-health.md`
- Reference (every run): `_shared/email-format.md`
- Reference (every run): `_shared/hard-limits.md`

Do NOT load: source code, `ideas.json` directly, earlier reports.

## Process
1. Run `uv run trader report eod`. It prints a structured Markdown report (Summary, Account & P&L, `1. Live Open Positions`, `2. Trades Executed Today`, `3. Watching — Not In Trade (Waiting For Entry Level)`, and `4. Feed Health` if any issues) and saves it under `reports/`. If it fails, report the exact error and skip to step 6.
2. Today's order decisions (timestamps are UTC):
   `sqlite3 journal.db "SELECT substr(ts,12,5), strategy, symbol, side, notional_usd, allowed, reason FROM events WHERE side IS NOT NULL AND substr(ts,1,10)=date('now') ORDER BY ts"`
3. Run the runner health checks in `_shared/runner-health.md`, including today-only error count, `trader deploy list`, and the overnight-position check.
4. Idea queue: `uv run trader ideas list --status backtested` (verified PAPER winners awaiting deploy approval). Do NOT list `proposed` or `shelved` counts as "promoted" — only highlight `backtested` PAPER winners waiting for owner approval. Optionally run `uv run trader catalysts stats` (read-only) to report accumulated Track B archetype hit rates if post-mortems exist.
5. Final message, plain English and terse, in this order:
   - **TL;DR box**: live position count + open unrealized P&L, today's P&L ($ and %), equity, trades executed today
   - `1. Live Open Positions` (with entry, current, open P&L $ & %, day P&L $, exit rule)
   - `2. Trades Executed Today` (fills + any blocked orders from step 2 translated to ET/PT, or "None")
   - `3. Watching — Not In Trade (Waiting For Entry Level)` (why each flat strategy did not trigger & exact level needed)
   - `4. Needs Attention` (today's real issues only, or "None")
   - `5. Action Queue` (count + ids of `backtested` PAPER winners awaiting deploy approval, or "None")
6. Email the same content per `_shared/email-format.md`.

## Outputs
- `reports/<date>-eod.md` (written by the command)
- the chat message and the EOD email

## Check
A person: the owner reads the email.
