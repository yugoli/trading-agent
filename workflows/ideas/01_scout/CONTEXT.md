# 01_scout - find new candidate ideas

One job: find at least 12 new, qualifying strategy ideas across varied styles (intraday, daily swing, event/calendar, long/inverse pairs) and the event calendar they must respect. No grading, no code.

## Inputs
- Reference (every run): `_shared/hard-limits.md`
- Reference (every run): `_shared/grading-rubric.md` (the "What qualifies" section only)
- Reference (every run): `_shared/event-filter.md`
- Working (this run): output of `uv run trader ideas list` and `uv run trader list`

Do NOT load: the source code, past `reports/`, `ideas.json` directly (use the CLI).

## Process
1. Run `uv run trader ideas list` and `uv run trader list`. Never re-add one of those or a trivial variant.
2. Search for rule-based strategies: `gh search repos` / `gh search code`, papers (SSRN/arXiv), and TradingView Pine script search tools if available. Deliberately spread across families: intraday momentum, intraday mean reversion, daily (`1d`) swing/mean-reversion, calendar/macro/earnings events, long/inverse ETF pairs, and **23/5 overnight strategies** (US equities run 23/5 starting Dec 6, 2026: Overnight 21:00-04:00 ET, Pre-Market 04:00-09:30, RTH 09:30-16:00, After-Hours 16:00-20:00, Maintenance 20:00-21:00 ET — e.g. thin-liquidity overnight overreaction mean-reversion into RTH open, post-maintenance 21:00 ET reopen flow, Asia/Europe session drift). Find 12 or more that qualify.
3. Pull the event calendar for the next ~10 trading days, per `_shared/event-filter.md`.
4. Write `reports/ideas/<date>/candidates.md`:
   - `## Event calendar`: one line per date, what it is, which symbols it affects.
   - One `## <title>` per candidate with: source URL, timeframe (`5m`, `15m`, `1h`, or `1d`), edge (why it makes money, who loses, what breaks it), rules in plain words ending in `EVENT FILTER:`, and target symbols (or `@core` / `@mega`).

## Outputs
- `reports/ideas/<date>/candidates.md`

## Check
The agent checks every candidate against this list and writes `reports/ideas/<date>/check-01.md`, first line `pass` or `fail: <why>`:
- 12 or more candidates (or explain if fewer after exhausting search)
- none matches a name in `trader list` or `trader ideas list`
- each has a source URL, timeframe, and rules ending in `EVENT FILTER:` that name concrete dates
- each meets "What qualifies" in the rubric
