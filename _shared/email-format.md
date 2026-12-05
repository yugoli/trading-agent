# Email format - every email this project sends

To li.liang1@gmail.com only, with the Gmail connector's send tool (see [hard-limits.md](hard-limits.md)). The body is HTML: headings, lists, real HTML tables. Never Markdown.

## Subjects

| Email | Subject |
|---|---|
| ideas | `Trading ideas <YYYY-MM-DD>: top <n> of <pool size>` |
| idea results (after approval) | `Trading idea results <YYYY-MM-DD>` |
| midday | `Trading midday <YYYY-MM-DD>: day P&L <signed amount>` |
| eod | `Trading EOD <YYYY-MM-DD>: day P&L <signed amount>` |

The body carries the same content as the final chat message. If the US market was closed today, say so in one line in chat and send no report email.

## Inline images

For each PNG, run `shasum -a 256 <absolute path>` and pass an attachment with content `sha256:<hash>:<absolute path>`, a filename, mimeType `image/png`, and `inline` true. Reference it in the HTML as `<img src="cid:attN">`, where N is its position in the attachments list.

Ideas email order: top-ideas scorecard (`cid:att0`), pool ranking (`cid:att1`), then each idea's rule graphic under that idea's heading (`cid:att2`, `att3`, ...).
