# 04_port-backtest - code and test approved ideas

One job: turn each approved idea into a strategy, prove it causal, and backtest it to a verdict.

## Inputs
- Working (this run): the owner's reply naming the approved ids
- Working (this run): output of `uv run trader ideas list --status proposed` (rules, symbols, source of each id)
- Reference (every run): `src/trader/strategy.py` (the strategy contract and `@register`)
- Reference (every run): one existing file in `src/trader/strategies/` of the same style, as an example
- Reference (every run): `_shared/event-filter.md`
- Reference (every run): `_shared/pm-discipline.md`
- Reference (every run): `_shared/hard-limits.md`

Do NOT load: the whole `src/` tree, `live.py`, past reports, ideas not approved today.

## Process
1. If there is no owner reply naming ids, stop.
2. Run `uv run trader ideas list --status proposed` and keep each approved id's rules, symbols and source. Then `uv run trader ideas set <id> approved` for each approved id, and set the other promoted ideas `rejected`. From here on, `--status approved` lists them.
3. For each approved idea, write one file, `src/trader/strategies/<name>.py`:
   - one pure, causal function: bars in, target position (0..1) per bar out
   - decorate with `@register(name, source=<url>, timeframe=..., edge=...)`
   - a comment noting what was dropped from the original
   - apply the EVENT FILTER using `data/events.csv`

   Then import it in `src/trader/strategies/__init__.py`. Add the name to `INTRADAY` in `tests/test_strategy.py` if it must be flat overnight.
4. Run `uv run pytest`, which includes the no-lookahead test. Fix the strategy, never the tests.
5. Run `uv run trader compare <symbols> --days 700 --cost-bps 2`. Read the verdict column and the sizing table. Report filtered vs unfiltered.
6. Run `uv run trader chart <strategy> <symbol>` for the best-scoring symbol and for every pair marked PAPER.
7. `uv run trader ideas set <id> backtested --note "<verdict summary with numbers>"`. If nothing earned PAPER, set it `rejected` with the reason.

## Outputs
- `src/trader/strategies/<name>.py`, plus edits to `__init__.py` and `tests/test_strategy.py`
- `reports/charts/<strategy>-<symbol>.png`
- idea status `backtested` or `rejected`

## Check
pytest and `verdict.judge` are the check. The agent writes `reports/ideas/<date>/check-04.md` (date = the id's date prefix):
- `pass` with the list of PAPER pairs, if pytest passed and at least one pair is PAPER
- `fail: <reason>` if pytest failed or no pair earned PAPER

A fail ends the pipeline. Report the numbers either way.
