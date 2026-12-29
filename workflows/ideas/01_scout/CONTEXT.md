# 01_scout - find new candidate ideas & live catalysts

One job: source at least 12 new, qualifying systematic strategy ideas across diverse alpha domains AND scan live breaking corporate/macro catalysts for the Tactical Event Sleeve (`catalysts.json`), plus the upcoming event calendar. No grading, no strategy code.

## Inputs
- Reference (every run): `_shared/hard-limits.md`
- Reference (every run): `_shared/grading-rubric.md` (the "What qualifies" section only)
- Reference (every run): `_shared/event-filter.md`
- Reference (every run): `_shared/catalyst-playbook.md`
- Working (this run): output of `uv run trader context brief`, `uv run trader list`, and `uv run trader catalysts list`

Do NOT load: the source code, past `reports/`, `ideas.json` directly (use the CLI).

## Process
1. Run `uv run trader catalysts expire && uv run trader catalysts postmortem && uv run trader context brief`. Never re-add an existing strategy, idea, trivial variant, or **inverse of a rejected loser** (use `uv run trader ideas check --title "..." --symbols "..."` before adding a candidate, and respect the archetype base rates in the brief when sizing Track B setups).
2. **Run the live catalyst scanner first:**
   `uv run trader catalysts scan --symbols @expanded --hours 36 --edgar-days 4 --out reports/ideas/<date>/catalysts.md`
   (Scans Alpaca News, SEC EDGAR 8-K/13D/Form 4 open-market insider buys, FINRA Reg SHO short-volume spikes, Polymarket, and Kalshi; pass `--with-13f` on 13F release weeks.)
   Also run `uv run trader feeds vix`, `uv run trader feeds cftc`, and `uv run trader feeds skew` when scouting macro/vol ideas, plus a quick web news check for major breaking market/M&A/corporate events in the last 24-48h (deal talks failing, acquisitions, spin-offs, lockup cliffs, activist campaigns, DOJ/FDA/tariff shocks, guidance surprises).
   - For each actionable live breaking catalyst (aim for **2–5 tactical setups** when real catalysts exist), propose a structured Track B setup via `uv run trader catalysts add ...` with explicit `archetype`, `direction` (`long` or `short_via_inverse`), `instrument` (inverse ETF proxy when bearish, e.g. `TSLA -> TSLQ`), `thesis`, `entry_rule`, `stop_pct`, `target_pct`, `expires`, and `size <= 0.20`.
   - Also ask: **what repeatable systematic strategy does this event inspire?** (e.g., Tesla–SpaceX deal talks failing -> systematic *M&A Deal-Break Volatility Reversion* or *8-K Item 1.02 Termination Drift* tested across historical `ma_event` / `sec_8k` events!).
3. **Scout 12+ fund-uninvestable candidates across the 4 capacity-constrained buckets** (**0/run cap** on pure price-bar patterns on `@core` index ETFs or `@mega` stocks — hard banned!):
   - **Bucket 1 — Odd-Lot Tenders & Small M&A (`< $1B` deal cap):** `SC TO-I`/`SC TO-T` odd-lot tenders (`<=99` sh proration exemption — mathematically unscalable for funds), split-offs, micro/small-cap merger arb where arbs skip float/deal size, rights offerings.
   - **Bucket 2 — CEFs & Muni Tax-Loss / Discount Dislocations (`@cef`, `@muni_cef`, `@all_cef`):** ADV \$1M–\$15M retail-dominated funds; Yahoo `X<SYM>X` discount-to-NAV z-scores, December muni tax-loss selling / January rebound, activist `13D` tender compression, distribution-cut overreactions.
   - **Bucket 3 — Small/Micro-Cap Corporate Actions & Forced Flows (`@smallcap`, sub-\$2B):** Form `10-12B`/`10-12G` spin-offs (mandate forced dumping days 1–10 → rebound), index deletions, small-cap Form 4 C-suite cluster buys (zero analyst coverage), small-cap PEAD (Martineau 2022), reverse splits / uplisting / secondary-offering flush rebounds.
   - **Bucket 4 — BDCs, Preferreds, Baby Bonds & Niche Thin ETFs (`@bdc`, `@small_etf`):** ADV \$2M–\$25M; ex-dividend retail churn, secondary-offering dips, rate-shock dislocations in high-yield credit/preferreds, thin sector/commodity ETF forced flows (`CSD`, `MNA`, `BDRY`, `WOOD`, `CWB`, `ICVT`).
   - Search across: `trader catalysts scan` (includes `sec_odd_lot`, `sec_spinoff`, `sec_form4`, `sec_edgar`), `trader cef scan`, SEC EDGAR, SSRN/arXiv/Quantpedia/QuantConnect/Alpha Architect, and retail special-situations write-ups.
4. Pull the event calendar for the next ~10 trading days, per `_shared/event-filter.md` (include known tender expiries, spin-off distributions, lockups, M&A milestones, and index deletions).
5. Write `reports/ideas/<date>/candidates.md`:
   - `## Event calendar`: one line per date, what it is, which symbols it affects.
   - `## Tactical catalysts (Track B)`: summary table of live breaking setups added to `catalysts.json` (or "None today" if genuinely quiet).
   - One `## <title>` per systematic candidate with: bucket (1–4), **Capacity moat:** (exact reason \$500M+ funds skip it: ADV cap, <\$2B cap, 99-sh odd-lot cap, mandate exclusion), source URL, timeframe (`1d` preferred; `15m`/`1h` allowed where liquid), session (`rth`), edge (why it makes money, who loses, what breaks it), rules in plain words ending in `EVENT FILTER:`, and target symbols (`@cef`, `@muni_cef`, `@bdc`, `@smallcap`, `@small_etf`, `@uninvestable`, or event-specific tickers).

## Outputs
- `reports/ideas/<date>/catalysts.md` (live multi-source scan dump)
- `reports/ideas/<date>/candidates.md`
- `catalysts.json` updated with any new `proposed` Track B setups

## Check
The agent checks every candidate against this list and writes `reports/ideas/<date>/check-01.md`, first line `pass` or `fail: <why>`:
- `trader catalysts scan` ran (note any feed warnings)
- 12 or more fund-uninvestable candidates spanning at least 3 of the 4 buckets (**0** pure index-ETF or megacap price-bar rules)
- none matches a name in `trader list` or `trader ideas check`
- each has an explicit **Capacity moat:** line, source URL, timeframe, and rules ending in `EVENT FILTER:` that name concrete dates
- each meets "What qualifies" in the rubric
- every added Track B catalyst has explicit `stop_pct`, `target_pct`, `expires`, and `size <= 0.20`
