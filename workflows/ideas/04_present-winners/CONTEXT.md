# 04_present-winners - email verified PAPER winners for owner deployment approval

One job: give the owner a crystal-clear funnel summary and hard backtest evidence (equity curves, holdout metrics, sizing, correlation) for every verified `backtested` PAPER winner so they can approve deployment to paper trading.

## Inputs
- Working (this run): `reports/ideas/<date>/check-03.md` (must start with `pass`)
- Working (this run): output of `uv run trader ideas list --status backtested`, `--status rejected`, and `uv run trader catalysts list --status proposed`
- Working (this run): `reports/ideas/<date>-ranking.png` (MUST be post-backtest: run `uv run trader ideas chart --date <date>` if not already refreshed in step 03) and `reports/charts/*.png`
- Working (this run): `reports/ideas/<date>/candidates.md` (the Event calendar section)
- Reference (every run): `_shared/chart-style.md`
- Reference (every run): `_shared/email-format.md`
- Reference (every run): `_shared/hard-limits.md`

Do NOT load: strategy source code, the grading rubric.

## Process
1. If `check-03.md` is missing or not `pass`, stop and report the exact failure.
2. Run `uv run trader ideas chart --date <YYYY-MM-DD>` so `reports/ideas/<date>-ranking.png` shows final Green (`PAPER WINNER`) / Red (`rejected`) outcomes instead of the pre-backtest rubric screen.
3. Lead with a **Top TL;DR Box** (never use the word "promoted" — use exact funnel stages):
   - `Funnel: <S> scouted -> <B> backtested -> <W> PAPER winners (ready to deploy) | <R> rejected in backtest | <H> shelved`
   - Clear action line: either **"Action needed: reply with ids to deploy: ..."** or **"No action needed today — 0 ideas passed backtesting."**
4. **Section 1 — PAPER Winners Ready For Your Approval** (for each `backtested` winner in rank order, or `"None today — 0 ideas cleared every backtest gate."`):
   - id, title, strategy name, timeframe, best symbol(s), recommended position size
   - walk-forward numbers: in-sample return %, holdout return %, holdout vs buy-and-hold, trades (single & pooled), profit factor, worst trade %, worst day %, 2 bps vs 5 bps check
   - edge (1-2 sentences) and biggest red flag
   - embed its equity curve PNG from `reports/charts/` (and optionally a rule graphic from `_shared/chart-style.md` in `ideas_charts/<id>.png`).
5. **Section 2 — Tactical Catalysts (Track B)** listing any `proposed` breaking-event setups from `trader catalysts list --status proposed` (id, archetype, symbol -> instrument, direction, headline, thesis, entry rule, stop %, target %, expiry, size) — or `"None today."`
6. **Section 3 — Rejected In Backtest (Not Traded)** — compact table of today's rejected ideas (title, pre-backtest rubric score, exact failed backtest gate & numbers) + embed the refreshed post-backtest `reports/ideas/<date>-ranking.png`, plus the upcoming Event calendar.
7. If there are any PAPER winners or proposed catalysts, end with: "Reply with the ids to deploy to paper trading (e.g. 'deploy 2026-12-06-a' or 'approve catalyst 2026-12-07-cat-a'); the rest will be rejected."
8. Send the same content by email per `_shared/email-format.md` (clean HTML, with post-backtest chart and equity curve PNGs inline).

## Outputs
- the chat message and the research results email (`Trading research <YYYY-MM-DD>: ...`)

## Check
A person: the owner replies approving which `backtested` winners to deploy. Nothing runs past this step without that reply in the same session.
