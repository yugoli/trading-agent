# Rule graphic - owner requirement, 2026-11-17

Every promoted idea gets one PNG at `ideas_charts/<id>.png` showing how it trades. Style reference: `ideas_charts/2026-11-16-*.png`.

## Making one

1. Copy `_tools/make_charts.py` to the session scratchpad and edit the dates (`DAYS`) and the ideas in the copy. Never edit the original.
2. Render: `uv run --with matplotlib python -I <scratchpad copy> ideas_charts`
3. Open each PNG with Read and fix overlapping labels before sending.

## Layout

- Top: id, title, one-line rule.
- Upper panel: schematic of entry, exit and stop on a price/time axis, labeled "schematic, not backtest". The source's headline numbers go in a side note.
- Lower panel: grid of symbols x next ~9 sessions. Hatched gray with the event name where the EVENT FILTER skips; light blue where the rule is active.
