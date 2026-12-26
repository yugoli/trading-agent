# Tactical Catalyst Playbook (Track B)

For live, breaking corporate or macro catalysts (e.g., Tesla–SpaceX merger talks failing, abrupt CEO exit, activist 13D stake, IPO lockup cliff, DOJ/FDA surprise, sharp Polymarket/Kalshi odds collapse) that cannot accumulate 30 historical walk-forward trades before the opportunity passes.

Track B runs alongside Track A (systematic backtested strategies) in `catalysts.json`, with tighter sizing and mandatory invalidation.

## Supported archetypes & default playbooks

| Archetype | Example trigger | Typical direction | Default structure |
|---|---|---|---|
| `deal_break` | Merger talks fail / deal terminated (e.g., TSLA–SpaceX talks break) | `short_via_inverse` (target/hyped leg) or `long` (acquirer relief / overreaction fade) | Trade initial repricing or failed-bounce breakdown via inverse ETF (`TSLQ`) or post-capitulation fade; 2–5 session expiry |
| `ma_announcement` | Buyout offer / merger talks confirmed | `long` (target or sympathy peers) | Breakout above first 15m/30m high after headline; 3–10 session expiry |
| `activist_13d` | Schedule 13D >=5% activist stake filed | `long` | Multi-day drift above filing-day VWAP/low; 10–20 session expiry |
| `insider_cluster` | >=2 C-suite Form 4 open-market buys within 5 days | `long` | Swing hold above cluster-week low; 15–30 session expiry |
| `lockup_expiry` | Mega IPO lockup cliff (e.g., SpaceX 180d unlock) | `short_via_inverse` pre-cliff or `long` post-absorption rebound | Define exact pre/post window; 3–10 session expiry |
| `spinoff` | Spin-off distribution / forced index selling | `long` | Buy after initial 3–5 day indiscriminate selling stabilizes; 15–30 session expiry |
| `odd_lot_tender` | Tender offer (`SC TO-I`/`SC TO-T`) with odd-lot priority (<=99 sh exempt from proration) | `long` | Verify spread, expiry, and proration exemption; buy <=99 sh below tender floor; 5–25 session expiry |
| `spinoff_form10` | Form `10-12B`/`10-12G` spin-off registration | `long` | Watchlist forced institutional dumping days 1–10 post-distribution -> rebound days 10–30 |
| `regulatory_shock` | FDA approval/CRL, DOJ/FTC lawsuit, tariff ruling | `long` or `short_via_inverse` | Trade drift with headline direction; tight stop on reversal; 2–5 session expiry |
| `buyback` | Large repurchase (>=5% float) or tender offer | `long` | Swing drift; 10–20 session expiry |
| `exec_change` | Abrupt CEO/CFO exit or turnaround hire | `short_via_inverse` or `long` | Fade or follow first-session range break; 3–10 session expiry |
| `earnings_shock` | Mid-cap/high-beta surprise + guidance raise/cut | `long` or `short_via_inverse` | Post-earnings drift (PEAD) on non-megacap names; 5–15 session expiry |
| `prediction_market_shift` | >=5pp 24h Polymarket/Kalshi odds jump on deal/Fed/tariff | `long` or `short_via_inverse` | Equity/ETF repricing lagging prediction-market odds; 2–7 session expiry |

## Hard guardrails

- **Paper only; owner approval required:** Scouts log setups as `proposed` via `uv run trader catalysts add ...`. Nothing moves to `approved` or trades without explicit owner approval.
- **Small fixed risk:** `size` is hard-capped in code at `0.20` (20% of `MAX_POSITION_USD`, default `0.10`).
- **Defined invalidation & asymmetry:** Every catalyst MUST specify `entry_rule`, `stop_pct` (`<= 25%`), `target_pct` (aim for `>= 1.5x stop_pct`), and `expires` (`YYYY-MM-DD`).
- **Bearish routing:** Bearish single-stock or index catalysts route through liquid inverse ETFs (`INVERSE_PROXIES` in `src/trader/catalysts.py`, e.g., `TSLA -> TSLQ`, `NVDA -> NVDS`, `QQQ -> PSQ`, `SPY -> SH`).
- **Automatic cleanup:** Run `uv run trader catalysts expire` each morning/evening to close out stale setups.
