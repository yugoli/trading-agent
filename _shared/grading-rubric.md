# Grading rubric - how every idea is scored

Each criterion is a whole number 0-5. The weighted total is a score out of 100; `trader ideas promote` proposes up to the top 10 scoring 60+ and shelves the rest. The weights live in code (`src/trader/ideas.py`); this file is the meaning of each grade.

Grade each idea on its own merits before comparing them. Never nudge grades to change the ranking or to clear 60.

| Criterion | Weight | 0 | 3 | 5 |
|---|---|---|---|---|
| edge | 5 | no reason given | plausible mechanism, loser on the other side is vague | specific mechanism, named counterparty forced or biased to lose, stated condition that breaks it |
| evidence | 5 | no results | 2 = in-sample backtest only; 4 = out-of-sample or walk-forward published | independent replication, or the author reports failures honestly |
| testability | 4 | discretionary | mechanical, needs a small script to pull a free historical feed or minor simplification | fully mechanical on free 1m-1d bars + existing free feeds (`data/events.csv`, Alpaca News, SEC EDGAR, yfinance) |
| asymmetry | 3 | no defined exit | defined stop and target near 1:1 | defined invalidation, wins designed to be 2x+ losses |
| novelty | 3 | duplicate of a strategy in `trader list` or an idea already in the queue | same family, different trigger or universe | a bet uncorrelated with everything tested so far (new asset class, catalyst type, or mechanism) |

## What qualifies as a candidate at all

- **Small-Account Uninvestability Mandate (mandatory `--capacity-moat`):** Every candidate MUST state why \$500M+ funds skip it — e.g., ADV \$1M–\$40M, market cap <\$2B, 99-share odd-lot tender cap, CEF/muni/BDC retail flows, small M&A (<\$1B deal size), or mandate/index forced selling (spin-offs, index deletions).
- **Hard ban on crowded price-bar strategies:** Pure price-bar patterns on `@core` index ETFs (`SPY`, `QQQ`, `IWM`, `DIA`, `TLT`) or `@mega` (`AAPL`, `MSFT`, `NVDA`, `AMZN`, `META`, `GOOGL`, `TSLA`) are disqualified (`edge=0`). Those tickers may only serve as macro regime filters or benchmarks.
- **Hard ban on inverting losers:** Never propose the inverse/fade of a rejected strategy (`edge=0`); losing strategies fail from costs and timing noise, not an inverted signal (Strategy Ledger: 0/14 inverted losers worked).
- **Hard ban on ML price-bar classifiers & known textbook dead-ends:** Never propose GBDT/RF price-bar classifiers, meta-labeling filters on weak entries, or re-testing settled textbook patterns (Crabel NR4/NR7, Gao 30m→30m, Fisher ACD, Larry Williams Oops, Raschke 80-20/Anti/Holy Grail, ICT/SMC, Camarilla/floor pivots, VIX contango timing, index lead-lag, 0DTE squeeze straddles). Note survivorship bias whenever testing dip-buying on `@smallcap`/`@bdc`/`@cef` (Yahoo/Alpaca omit delisted names).
- **Primary universes:** `@uninvestable` (`@cef`, `@muni_cef`, `@bdc`, `@smallcap`, `@small_etf`) and small-cap event/filing tickers.
- **Bars & sessions:** Minute-to-daily (`1m`, `5m`, `15m`, `30m`, `1h`, `1d`) bars; regular (`rth`: 9:30-16:00 ET), extended (`4:00-20:00 ET`), or `23x5` overnight sessions (21:00-20:00 ET, maintenance 20:00-21:00 ET). Small-capacity strategies require collared RTH limit orders (`limit_order=True`, `max_spread_bps <= 35`) and must survive `10 bps` base / `20 bps` stress testing.
- **Free event & catalyst data allowed:** `data/events.csv` (`fomc`, `cpi`, `nfp`, `pce`, `treasury_auction`, `ex_dividend`, `earnings_*`, `supply`, `ma_event`, `sec_8k`, `activist_13d`, `insider_buy`, `lockup_expiry`, `index_change`, `news_shock`, `analyst_revision`), Alpaca `NewsClient`, SEC EDGAR public APIs (`SC TO-I/T` odd-lot tenders, `10-12B/G` spin-offs, Form 4, 13D, 8-K), Polymarket/Kalshi public APIs, Yahoo `X<SYM>X` CEF NAVs, and `yfinance` fundamentals/revisions.
- **Execution contract:** Explicit mechanical entry and exit rules expressible as long-only `0..1` or signed long/inverse ETF pair `-1..1` (deployable via `--short-symbol`). No options, futures, crypto, L2 order-book, or paid data.
- **Breaking one-off events (Track B):** Live breaking catalysts (odd-lot tenders, spin-offs, small M&A, activist 13D) that cannot wait for 30 historical walk-forward trades go into `catalysts.json` per `_shared/catalyst-playbook.md` instead of being forced through the 30-trade systematic rubric.
