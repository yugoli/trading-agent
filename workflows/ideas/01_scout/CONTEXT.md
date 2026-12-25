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
1. Run `uv run trader catalysts expire && uv run trader catalysts postmortem && uv run trader context brief`. Never re-add an existing strategy, idea, or trivial variant (use `uv run trader ideas check --title "..." --symbols "..."` before adding a candidate, and respect the archetype base rates in the brief when sizing Track B setups).
2. **Run the live catalyst scanner first:**
   `uv run trader catalysts scan --symbols @expanded --hours 36 --edgar-days 4 --out reports/ideas/<date>/catalysts.md`
   (Scans Alpaca News, SEC EDGAR 8-K/13D/Form 4 open-market insider buys, FINRA Reg SHO short-volume spikes, Polymarket, and Kalshi; pass `--with-13f` on 13F release weeks.)
   Also run `uv run trader feeds vix`, `uv run trader feeds cftc`, and `uv run trader feeds skew` when scouting macro/vol ideas, plus a quick web news check for major breaking market/M&A/corporate events in the last 24-48h (deal talks failing, acquisitions, spin-offs, lockup cliffs, activist campaigns, DOJ/FDA/tariff shocks, guidance surprises).
   - For each actionable live breaking catalyst (aim for **2–5 tactical setups** when real catalysts exist), propose a structured Track B setup via `uv run trader catalysts add ...` with explicit `archetype`, `direction` (`long` or `short_via_inverse`), `instrument` (inverse ETF proxy when bearish, e.g. `TSLA -> TSLQ`), `thesis`, `entry_rule`, `stop_pct`, `target_pct`, `expires`, and `size <= 0.20`.
   - Also ask: **what repeatable systematic strategy does this event inspire?** (e.g., Tesla–SpaceX deal talks failing -> systematic *M&A Deal-Break Volatility Reversion* or *8-K Item 1.02 Termination Drift* tested across historical `ma_event` / `sec_8k` events!).
3. **Scout 12+ systematic candidates across at least 4 distinct sourcing areas** (cap index-ETF pure price-bar patterns at **max 3 per run** so the pool stays diverse):
   - **Area 1 — Breaking News, M&A & Corporate Events:** deal breaks/terminations (`ma_event`, `sec_8k`), merger sympathy/overreaction, spin-offs, IPO lockups (`lockup_expiry`), share buybacks, guidance shocks (`news_shock`).
   - **Area 2 — SEC Filing Signals (EDGAR):** Form 4 open-market insider cluster buys (`insider_buy`, via `trader feeds form4`), Schedule 13D activist stakes (`activist_13d`), Form 8-K Item 5.02 CEO/CFO exits, 13F institutional consensus adds (`trader feeds 13f`).
   - **Area 3 — Prediction Markets & Event Odds:** Polymarket & Kalshi probability shifts on M&A approval/failure, FOMC/CPI, tariffs, FDA/antitrust -> lagging equity/ETF repricing.
   - **Area 4 — Cross-Asset, Volatility & Sector Rotation (`@sectors`, `@macro`):** Cboe VIX term structure (`trader feeds vix`), CFTC Leveraged Funds positioning (`trader feeds cftc`), option 25-delta skew (`trader feeds skew`), bonds/equities (`TLT`/`IEF`/`HYG`/`LQD`), commodities & FX (`GLD`/`SLV`/`USO`/`UUP`), international ETFs (`EEM`/`EFA`/`FXI`/`EWJ`), sector momentum/mean-reversion (`XBI`/`KRE`/`SMH`/`XLE`/`XLF`/`XHB`).
   - **Area 5 — Mid-Cap & High-Beta Single-Stock Catalysts (`@midcap`, `@highbeta`):** PEAD outside megacaps (where Martineau 2022 shows drift persists), analyst upgrades/downgrades (`analyst_revision`), FINRA Reg SHO short-volume extremes (`trader feeds short-vol`), short-interest squeezes, high-vol earnings/news breakouts.
   - **Area 6 — Index Rebalances & Calendar/Supply Flows:** S&P 500 / Nasdaq-100 / Russell adds & deletes (`index_change`), Treasury auctions (`treasury_auction`), ex-dividend capture (`ex_dividend`), quarter/month-end flows.
   - **Area 7 — Intraday, 23x5 Overnight & Signed Long/Inverse Pairs:** RTH or `23x5` overnight (21:00–04:00 ET, post-maintenance 21:00 reopen, pre-market 04:00–09:30), plus deployable signed pairs (`TSLA`/`TSLQ`, `NVDA`/`NVDS`, `COIN`/`CONI`, `QQQ`/`PSQ`, `SPY`/`SH`).
   - Search across: `trader catalysts scan`, web/financial news, SEC EDGAR, SSRN/arXiv/Quantpedia/QuantConnect/Alpha Architect, TradingView Pine scripts, and GitHub (`gh search repos` if installed, else web search).
4. Pull the event calendar for the next ~10 trading days, per `_shared/event-filter.md` (include known lockups, M&A milestones, and mega-supply dates).
5. Write `reports/ideas/<date>/candidates.md`:
   - `## Event calendar`: one line per date, what it is, which symbols it affects.
   - `## Tactical catalysts (Track B)`: summary table of live breaking setups added to `catalysts.json` (or "None today" if genuinely quiet).
   - One `## <title>` per systematic candidate with: sourcing area, source URL, timeframe (`5m`, `15m`, `1h`, or `1d`), session (`rth`/`extended`/`23x5`), edge (why it makes money, who loses, what breaks it), rules in plain words ending in `EVENT FILTER:`, and target symbols (e.g. `@core`, `@mega`, `@sectors`, `@macro`, `@highbeta`, `@midcap`, `@expanded`, or specific pair).

## Outputs
- `reports/ideas/<date>/catalysts.md` (live multi-source scan dump)
- `reports/ideas/<date>/candidates.md`
- `catalysts.json` updated with any new `proposed` Track B setups

## Check
The agent checks every candidate against this list and writes `reports/ideas/<date>/check-01.md`, first line `pass` or `fail: <why>`:
- `trader catalysts scan` ran (note any feed warnings)
- 12 or more systematic candidates spanning at least 4 distinct sourcing areas (at most 3 index-ETF pure price-bar rules)
- none matches a name in `trader list` or `trader ideas list`
- each has a source URL, timeframe, and rules ending in `EVENT FILTER:` that name concrete dates
- each meets "What qualifies" in the rubric
- every added Track B catalyst has explicit `stop_pct`, `target_pct`, `expires`, and `size <= 0.20`
