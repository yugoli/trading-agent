# 05_deploy - paper-trade owner-approved PAPER winners

One job: put each owner-approved `backtested` PAPER strategy on the paper runner, and confirm it is live.

## Inputs
- Working (this run): the owner's reply naming the approved `backtested` ids
- Working (this run): output of `uv run trader ideas list --status backtested`
- Working (this run): output of `uv run trader deploy list`
- Reference (every run): `_shared/email-format.md`
- Reference (every run): `_shared/hard-limits.md`

Do NOT load: strategy source, past reports, `.env`.

## Process
1. If there is no owner reply naming ids, stop.
2. For each approved id:
   - `uv run trader ideas set <id> approved`
   - For each PAPER symbol whose slot in `deployments.json` is free:
     - For long-only strategies: `uv run trader deploy add <strategy> <symbol> --size <fraction from backtest sizing>`
     - For signed long/inverse pair strategies: `uv run trader deploy add <strategy> <long_symbol> --short-symbol <inverse_symbol> --size <fraction>`
     - `uv run trader ideas set <id> paper`
   - For any owner-approved Track B catalyst ids:
     - `uv run trader catalysts set <id> approved --note "owner approved"`
   - `deploy add` refuses a sleeve without a `PAPER` overfit-gate record. Report the refusal to the owner. Pass `--owner-override "<reason>"` only when the owner's reply in this session asks for that sleeve despite the gate, quoting their reason.
   - To stop a sleeve that holds a position, use `uv run trader deploy shadow <symbol>`: no new entries, signals still logged, and the position exits by its own rule. `deploy remove` leaves the position with nothing to close it.
   - Skip a symbol that is already deployed and say so.
   - Set any unapproved `backtested` winners from the same batch to `rejected` if the owner said to drop the rest.
3. Restart the runner so it picks up the deployments: `launchctl kickstart -k gui/$(id -u)/com.trading-agent.paper`
4. Report the updated `trader deploy list` and confirm via chat and email per `_shared/email-format.md`.

## Outputs
- new rows in `deployments.json`; idea status `paper`
- confirmation message and email

## Check
A script check: `tail -5 logs/paper.log` must show the new symbol in the 'deployed' or 'subscribed to bars' line (or clean market-closed sleep message). Write `reports/ideas/<date>/check-05.md`, first line `pass` or `fail: <the log lines>`.
