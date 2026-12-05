# 03_present - show the owner the promoted ideas

One job: give the owner what they need to approve or reject each promoted idea, in chat and by email.

## Inputs
- Working (this run): `reports/ideas/<date>/check-02.md` (must start with `pass`)
- Working (this run): output of `uv run trader ideas list --status proposed` and `--status shelved`
- Working (this run): `reports/ideas/<date>-top.png`, `reports/ideas/<date>-ranking.png`
- Working (this run): `reports/ideas/<date>/candidates.md` (the Event calendar section)
- Reference (every run): `_shared/chart-style.md`
- Reference (every run): `_shared/email-format.md`
- Reference (every run): `_shared/hard-limits.md`

Do NOT load: the source code, the rubric (grades are already set), other days' charts except the style reference.

## Process
1. If `check-02.md` is missing or not `pass`, stop and say so.
2. If nothing was promoted, say "No idea cleared 60/100 today", send the ranking chart only, and stop.
3. Draw one rule graphic per promoted idea, per `_shared/chart-style.md`. Send every PNG in chat with SendUserFile.
4. Final message, terse. For each promoted idea, in rank order:
   - id, title, score /100, the five grades, source link
   - edge (1-2 sentences), rules (2-4 bullets)
   - what the source's own results say, biggest red flag, symbols to test

   Then: a compact table of the shelved ideas (title, score, one-phrase reason), then the Event calendar section, then the two tool chart paths.

   End with: "Reply with the ids to approve (e.g. 'approve a, c'); the rest get rejected."
5. Email the same content per `_shared/email-format.md`.

## Outputs
- `ideas_charts/<id>.png` for each promoted idea
- the chat message and the ideas email

## Check
A person: the owner replies with the ids to approve. Nothing runs past this step without that reply in the same session. No reply means the run ends here, and the ideas stay `proposed`.
