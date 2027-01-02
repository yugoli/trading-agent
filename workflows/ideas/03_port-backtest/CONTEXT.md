# 03_port-backtest - automatically code and backtest promoted ideas

One job: turn every `proposed` idea into a causal strategy, prove no lookahead with `pytest`, run walk-forward backtests across its target symbols and `@core`, and separate verified `PAPER` winners from `PASS` rejections.

## Inputs
- Working (this run): `reports/ideas/<date>/check-02.md` (must start with `pass`, when running inside the daily pipeline)
- Working (this run): output of `uv run trader ideas list --status proposed`
- Reference (every run): `src/trader/strategy.py` (the strategy contract and `@register`)
- Reference (every run): one existing file in `src/trader/strategies/` of the same style, as an example
- Reference (every run): `_shared/event-filter.md`
- Reference (every run): `_shared/pm-discipline.md`
- Reference (every run): `_shared/hard-limits.md`

Do NOT load: the whole `src/` tree, `live.py`, past reports.

## Process
1. Run `uv run trader ideas list --status proposed`. If none exist, write `pass: nothing to backtest` to `reports/ideas/<date>/check-03.md` and proceed to step 04.
2. For each proposed idea, write one file `src/trader/strategies/<name>.py`:
   - one pure, causal function: bars in, target position (`0..1`, or `-1..1` if `signed=True`) per bar out
   - decorate with `@register(name, source=<url>, timeframe=..., edge=...)` (`1d` allowed for daily/swing/event ideas). **Small-capacity requirement:** every strategy targeting `@cef`, `@muni_cef`, `@bdc`, `@smallcap`, `@small_etf`, or `@uninvestable` MUST set `limit_order=True, max_spread_bps=35` (or tighter).
   - a comment noting any simplification vs the original source
   - apply the EVENT FILTER using `data/events.csv` where applicable
   - import it in `src/trader/strategies/__init__.py` and add to `INTRADAY` in `tests/test_strategy.py` if it must be flat overnight.
3. Run `uv run pytest`, which includes the no-lookahead test. Fix the strategy, never the tests.
4. For each strategy (screen **dev-only first** so holdout stays blind until `verify`):
   - **Small-capacity realistic costs:** use `--cost-bps 10` as base (which automatically stress-tests at `2x = 20 bps` in `trader verify`!) and `--min-adv-m 1 --max-adv-m 50` when screening `@smallcap` / `@small_etf` / `@uninvestable` universes.
   - Long-only intraday (`5m`/`15m`/`1h`, `session="rth"`): run `uv run trader compare <idea symbols or @smallcap/@small_etf> --strategy <name> --days 700 --cost-bps 10 --min-adv-m 1 --max-adv-m 50 --dev-only --idea-id <id>`.
   - Extended / `23x5` overnight strategies (`session="23x5"`): register with `session="23x5"` and screen with `--cost-bps 10 --dev-only --idea-id <id>` (stress at 15–20 bps; live runner automatically uses collared limit orders with `extended_hours=True`).
   - Daily (`1d`) / event-driven / CEF / BDC strategies: refresh events/CEFs if needed (`uv run python scripts/build_events.py --all-feeds`, `uv run trader cef refresh`) and run `uv run trader compare <idea symbols or @all_cef/@bdc/@smallcap/@uninvestable> --strategy <name> --days 2500 --cost-bps 10 --min-adv-m 1 --max-adv-m 50 --dev-only --idea-id <id>`.
   - Signed pair (`signed=True`): run `uv run trader verify <name> <long_sym> --short-symbol <short_sym> --days 700 --cost-bps 10 --idea-id <id> --coach` first (and `uv run trader pair <name> <long_sym> <short_sym> --days 700 --cost-bps 10 20 --idea-id <id>` only on dev survivors).
   - For dev survivors, run full `uv run trader compare ... --cost-bps 10` and `--cost-bps 20` to inspect both single-symbol `PAPER` verdicts and the `POOLED PAPER` basket verdict (essential for event/calendar/filing/CEF strategies across wider baskets like `@all_cef`, `@bdc`, `@smallcap`, `@uninvestable`).
5. For every idea surviving dev screening (or earning single-symbol `PAPER` / `POOLED PAPER`):
   - Run the two-stage verifier against dev + trial ledger (`config/verifier.json`, `registry/trials.jsonl`):
     `uv run trader verify <name> <best_symbol> --days 700 --cost-bps 10 --idea-id <id> --coach` (use `--days 2500` for `1d` strategies; add `--short-symbol <inverse_etf>` for signed pairs).
   - **Hypothesis-first & anti-rescue discipline (max 2 retries / 3 total attempts):** If `dev_passed` is `false`, inspect ONLY the `--coach` JSON (`dev`, `folds_sharpe`, `dsr_dev`, `cost_stress_return_pct`, `delay_stress_return_pct`, `ex_top_days`, `daily_t`, `random_entry`, `mcpt`, `dev_fails` — holdout stays blind).
     - **Do NOT slap post-hoc gates, regime filters, sizing dials, or exit tweaks onto a losing base entry.** Filters do not rescue entries with no edge (Strategy Ledger: 0/57 gates, 0/19 exits rescued a dead entry). Only retry to fix a concrete coding/data bug or test a pre-declared structural hypothesis from step 01; never grid-search magic numbers.
     - **Bugs look like edges:** if a result looks unusually strong, audit first for cross-timeframe join lookahead (backward/completed bar only), time-of-day filters disguised as indicator gates, missing-day/stale-quote gaps, unadjusted splits/dividends, or 1-bar delay collapse.
     - Re-run `uv run pytest` and `uv run trader verify ... --coach`. Every attempt appends to `registry/trials.jsonl` so DSR honestly penalizes the extra trials.
     - Stop after 3 total dev attempts. If still failing dev (including MCPT `p > 0.05`, random-entry control `< 95%`, ex-top-10 days `<= 0`, 1-bar delay `<= 0`, or 2x cost stress), treat as `PASS` and reject in step 6.
   - Only pass `--check-holdout` (without `--coach`) on the best dev survivor of the run (respects the 30-day rolling holdout touch budget).
   - **Overfit gate (required for PAPER):** add the strategy's parameter neighbourhood (each key parameter +-20-30%) to `FAMILIES` in `src/trader/overfit_variants.py`, then run `uv run trader gate run <name> <symbol>`. `PAPER` = eligible to present; `SHADOW` = log signals only, no orders; `REJECT` = reject. Never re-tune after the gate has opened the holdout.
   - Run `uv run trader chart <strategy> <best_symbol> --holdout-start 2026-06-01` (and each `PAPER` pair) to generate `reports/charts/<strategy>-<symbol>.png`.
   - Set status to `backtested`: `uv run trader ideas set <id> backtested --note "<verdict summary with IS/HO returns, trades, PF, DSR, MCPT p, folds, sizing, 2bp vs 5bp>"`.
6. For every idea that earned `PASS` on both single-symbol and pooled verdicts:
   - Remove its unmerged strategy file or leave cleanly noted, and set status to `rejected`: `uv run trader ideas set <id> rejected --note "PASS: <specific failed gates and numbers>"`.
   - Re-run `uv run pytest` so the test suite ends green.
7. Regenerate today's ranking chart with final post-backtest outcomes so step 04 never embeds the stale pre-backtest screen:
   `uv run trader ideas chart --date <YYYY-MM-DD>`

## Outputs
- `src/trader/strategies/<name>.py` for verified winners (plus `__init__.py` and `tests/test_strategy.py`)
- `reports/charts/<strategy>-<symbol>.png` for every `PAPER` / `POOLED PAPER` winner
- `ideas.json` updated (`proposed -> backtested` for winners, `proposed -> rejected` for losers)

## Check
`pytest` and `verdict.judge` / `verdict.judge_pooled` are the check. Write `reports/ideas/<date>/check-03.md`:
- `pass: <N> PAPER winners, <M> rejected` if `pytest` passed (even if `N == 0`, so step 04 emails the summary)
- `fail: <reason>` only if `pytest` failed or backtests errored out
