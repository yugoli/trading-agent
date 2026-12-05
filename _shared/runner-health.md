# Runner health - checks shared by the midday and eod reports

Run from the repo root:

1. Runner alive: `pgrep -f "bin/trader paper" | wc -l` (0 = down).
2. Deployed strategies: `uv run trader deploy list`
3. Today's errors only: `grep "^$(date +%Y-%m-%d)" logs/paper.log | grep -c -E "ERROR|Traceback"` (do NOT report cumulative historical counts from prior days).
4. Recent lines: `tail -5 logs/paper.log`

## What goes under "Needs attention"

At most 3 bullets, real issues from today only:

- runner down
- a risk limit hit
- orders blocked
- zero bars seen during market hours (9:30-16:00 ET)
- errors or tracebacks logged today
- eod only: a non-zero position after 16:00 ET in an intraday strategy (`INTRADAY` in `tests/test_strategy.py`). Flag it loudly.

If none apply, write "Nothing needs attention."
