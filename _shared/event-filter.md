# Event filter - owner requirement, 2026-11-16

Every idea must account for the economic calendar, news and earnings.

## Calendar to pull (next ~10 trading days)

- US high-impact macro: TradingView economic calendar, `min_importance` 1 (CPI, NFP, FOMC, PCE, GDP, retail sales).
- Earnings dates of the top-10 holdings of each ETF proposed: TradingView earnings calendar.
- Large supply events: IPOs and secondaries of $10B or more.
- Major headlines for those names: TradingView news; web search if needed.

## What each idea's rules must say

`--rules` ends with an `EVENT FILTER:` clause. For each of these four, state whether the strategy skips entry, flattens, or trades through, and why:

1. macro days
2. constituent earnings
3. mega-supply days
4. news-proxy days: |open gap| > 2x the 20-day median

Name the concrete upcoming dates that trigger it.

## When an idea is ported

The strategy reads `data/events.csv` (built by `uv run python scripts/build_events.py`, history included). The backtest must report filtered vs unfiltered.
