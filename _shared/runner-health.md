# Runner health - checks shared by the midday and eod reports

Run from the repo root:

1. Runner alive: `pgrep -f "bin/trader paper" | wc -l` (0 = down).
2. Errors: `grep -c -E "ERROR|Traceback" logs/paper.log`
3. Recent lines: `tail -5 logs/paper.log`

## What goes under "Needs attention"

At most 3 bullets, real issues only:

- runner down
- a risk limit hit
- orders blocked
- zero bars seen during market hours (9:30-16:00 ET)
- errors in the log
- eod only: a non-zero position after 16:00 ET in an intraday strategy (`INTRADAY` in `tests/test_strategy.py`). Flag it loudly.

If none apply, write "Nothing needs attention."
