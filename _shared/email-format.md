# Email format - every email this project sends

To the owner's email address configured in local agent context (`~/.claude/CLAUDE.md`) only, with the Gmail connector's send tool (see [hard-limits.md](hard-limits.md)). The body is HTML: headings, lists, real HTML tables. Never Markdown.

## Subjects

| Email | Subject |
|---|---|
| ideas / backtest winners | `Trading research <YYYY-MM-DD>: <n> PAPER winners (<m> tested)` |
| deploy confirmation (after approval) | `Trading deploy <YYYY-MM-DD>: <n> added to paper` |
| midday | `Trading midday <YYYY-MM-DD>: day P&L <signed amount>` |
| eod | `Trading EOD <YYYY-MM-DD>: day P&L <signed amount>` |

The body carries the same content as the final chat message. Lead midday/EOD emails with a 1-2 sentence plain-English summary before the table. If the US market was closed today, say so in one line in chat and send no report email.

## Inline images

For each PNG, run `shasum -a 256 <absolute path>` and pass an attachment with content `sha256:<hash>:<absolute path>`, a filename, mimeType `image/png`, and `inline` true. Reference it in the HTML as `<img src="cid:attN">`, where N is its position in the attachments list.

Research email order: pool ranking (`cid:att0`), then each PAPER winner's backtest equity curve (`cid:att1`, `att2`, ...) and rule graphic where helpful.
