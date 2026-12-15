# Email format - every email this project sends

To the owner's email address configured in local agent context (`~/.claude/CLAUDE.md`) only, with the Gmail connector's send tool (see [hard-limits.md](hard-limits.md)). The body is clean, scannable HTML: headings, callout box at the top, real HTML tables with light borders and padding. Never raw Markdown.

## Subjects

| Email | Subject |
|---|---|
| ideas / backtest winners | `Trading research <YYYY-MM-DD>: <n> PAPER winners (<m> tested)` |
| deploy confirmation (after approval) | `Trading deploy <YYYY-MM-DD>: <n> added to paper` |
| midday | `Trading midday <YYYY-MM-DD>: <k> live, day P&L <signed amount>` |
| eod | `Trading EOD <YYYY-MM-DD>: <k> live, day P&L <signed amount>` |

## Clarity rules (mandatory for every email)

1. **Top TL;DR box (first thing the owner sees, 2-3 lines max):**
   - **Research emails:** explicit funnel counts + clear action line:
     - `Funnel: <S> scouted -> <B> backtested -> <W> PAPER winners (ready to deploy) | <R> rejected in backtest | <H> shelved`
     - Action line: either **"Action needed: reply with ids to deploy: ..."** or **"No action needed today — 0 ideas passed backtesting."**
     - **NEVER use the word "promoted" in the email.** "Promoted" in step 02 only means "queued for auto-backtesting", NOT "recommended to the owner". Always run `uv run trader ideas chart --date <YYYY-MM-DD>` AFTER step 03 so the attached ranking chart shows final Green (PAPER winner) / Red (rejected) outcomes, never the pre-backtest screen.
   - **Midday / EOD emails:**
     - Line 1: **Live trades & P&L:** `<k> live position(s) (open P&L $<x>) | Today's P&L $<y> (<z>%) | Equity $<eq>`
     - Line 2: **Execution today:** `<buys> buys, <sells> sells` (or `No trades executed — all flat strategies are waiting for their entry levels below`)
2. **Always separate LIVE positions from FLAT/WATCHING strategies** in midday/EOD emails:
   - Section 1: **Live Open Positions** (Strategy, Symbol, Shares, Entry $, Current $, Value $, Open P&L $ & %, Day P&L $, Exit Rule / Target) — or `"None — 100% cash right now."`
   - Section 2: **Trades Executed Today** (exact fills + any blocked orders with reason) — or `"No trades executed today."`
   - Section 3: **Watching — Not In Trade (Waiting For Entry Level)** (Strategy, Symbol, Status, Last $, Exact Trigger / Level Needed To Enter, Size)
   - Section 4: **Needs Attention** (real issues only, or `"None"`)
3. **If the US market was closed today**, say so in one line in chat and send no midday/EOD report email.

## Inline images

For each PNG, run `shasum -a 256 <absolute path>` and pass an attachment with content `sha256:<hash>:<absolute path>`, a filename, mimeType `image/png`, and `inline` true. Reference it in the HTML as `<img src="cid:attN">`, where N is its position in the attachments list.

Research email order: post-backtest funnel chart (`cid:att0`, regenerated via `trader ideas chart --date <YYYY-MM-DD>`), then each PAPER winner's backtest equity curve (`cid:att1`, `att2`, ...) and rule graphic where helpful.
