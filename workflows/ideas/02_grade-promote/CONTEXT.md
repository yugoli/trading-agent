# 02_grade-promote - grade the pool, promote top 10

One job: grade every candidate, add all of them to the pool, and let the tool promote up to 10 ideas scoring 60+ for automatic backtesting.

## Inputs
- Working (this run): `reports/ideas/<date>/candidates.md`
- Working (this run): `reports/ideas/<date>/check-01.md` (must start with `pass`)
- Reference (every run): `_shared/grading-rubric.md`
- Reference (every run): `_shared/hard-limits.md`

Do NOT load: the source code, `ideas.json` directly, other days' candidates.

## Process
1. If `check-01.md` is missing or not `pass`, stop and say so.
2. Grade each candidate on its own, 0-5 per criterion, before comparing any of them.
3. Add every candidate, including weak ones (they record what was considered):
   `uv run trader ideas add --id <date>-<letter> --created <date> --title "<short name>" --source "<url>" --edge "<...>" --rules "<... EVENT FILTER: ...>" --symbols "<A,B,C>" --capacity-moat "<why $500M+ funds skip it>" --grades "edge=N,evidence=N,testability=N,asymmetry=N,novelty=N" --rationale "<1-2 sentences, name the weakest criterion>"`
4. Grade any idea `trader ideas list` shows as ungraded: `uv run trader ideas grade <id> --grades "..." --rationale "..."`.
5. Run `uv run trader ideas promote --date <date> --top 10`. Never promote, shelve or re-rank by hand.

## Outputs
- ideas added to `ideas.json` (status `proposed` or `shelved`)
- `reports/ideas/<date>-top.png` and `reports/ideas/<date>-ranking.png` (paths printed by `promote`)

## Check
The `promote` command is the check: the 60/100 cutoff and `--top 10` limit are in code. The agent writes `reports/ideas/<date>/check-02.md`: `pass` if `promote` exited 0 and printed chart paths, else `fail: <error text>`. Fewer than 10 promoted is a pass. None promoted is a pass too: step 03 is skipped and step 04 sends only the ranking.
