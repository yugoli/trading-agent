# 04_present-winners - email verified PAPER winners for owner deployment approval

One job: give the owner the hard backtest evidence (equity curves, holdout metrics, sizing, correlation) for every verified `backtested` PAPER winner so they can approve deployment to paper trading.

## Inputs
- Working (this run): `reports/ideas/<date>/check-03.md` (must start with `pass`)
- Working (this run): output of `uv run trader ideas list --status backtested`, `--status rejected`, and `uv run trader catalysts list --status proposed`
- Working (this run): `reports/ideas/<date>-ranking.png` and `reports/charts/*.png` generated in step 03
- Working (this run): `reports/ideas/<date>/candidates.md` (the Event calendar section)
- Reference (every run): `_shared/chart-style.md`
- Reference (every run): `_shared/email-format.md`
- Reference (every run): `_shared/hard-limits.md`

Do NOT load: strategy source code, the grading rubric.

## Process
1. If `check-03.md` is missing or not `pass`, stop and report the exact failure.
2. Start with a 2-sentence plain-English headline: how many ideas were scouted, how many auto-backtested, and how many cleared `PAPER` / `POOLED PAPER`.
3. For each `backtested` PAPER winner (in rank order):
   - id, title, strategy name, timeframe, best symbol(s), recommended position size
   - walk-forward numbers: in-sample return %, holdout return %, holdout vs buy-and-hold, trades (single & pooled), profit factor, worst trade %, worst day %, 2 bps vs 5 bps check
   - edge (1-2 sentences) and biggest red flag
   - embed its equity curve PNG from `reports/charts/` (and optionally a rule graphic from `_shared/chart-style.md` in `ideas_charts/<id>.png`).
4. Include a **Tactical Catalysts (Track B)** section listing any `proposed` breaking-event setups from `trader catalysts list --status proposed` (id, archetype, symbol -> instrument, direction, headline, thesis, entry rule, stop %, target %, expiry, size).
5. Include a compact table of today's rejected ideas (title, score, exact failed backtest gate & numbers) so the owner sees the research velocity, plus the upcoming Event calendar.
6. If 0 systematic ideas passed backtesting today, state that clearly in one line, still show any proposed Tactical Catalysts, the rejected-tests table, and ranking chart.
7. End with: "Reply with the ids to deploy to paper trading (e.g. 'deploy 2026-12-06-a' or 'approve catalyst 2026-12-07-cat-a'); the rest will be rejected."
8. Send the same content by email per `_shared/email-format.md` (with equity curve PNGs inline).

## Outputs
- the chat message and the research results email (`Trading research <YYYY-MM-DD>: ...`)

## Check
A person: the owner replies approving which `backtested` winners to deploy. Nothing runs past this step without that reply in the same session.
