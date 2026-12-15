from __future__ import annotations

import html
import re

LIMIT = 4000


def md_to_html(text: str) -> str:
    parts = re.split(r"```", text)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            lang, _, body = part.partition("\n")
            if not body and not re.fullmatch(r"[\w+-]*", lang.strip()):
                body, lang = part, ""
            cls = f' class="language-{html.escape(lang.strip())}"' if lang.strip() else ""
            out.append(f"<pre><code{cls}>{html.escape(body.rstrip())}</code></pre>")
        else:
            out.append(_inline(part))
    return "".join(out)


def _inline(t: str) -> str:
    codes: list[str] = []

    def keep(m):
        codes.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00{len(codes) - 1}\x00"

    t = re.sub(r"`([^`\n]+)`", keep, t)
    t = html.escape(t, quote=False)
    t = re.sub(r"^#{1,6}\s+(.+)$", r"<b>\1</b>", t, flags=re.M)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t, flags=re.S)
    t = re.sub(r"__(.+?)__", r"<u>\1</u>", t, flags=re.S)
    t = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)\*(?![\w*])", r"<i>\1</i>", t)
    t = re.sub(r"~~(.+?)~~", r"<s>\1</s>", t)
    t = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
               lambda m: f'<a href="{m.group(2).replace(chr(34), "%22")}">{m.group(1)}</a>', t)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], t)


def split_text(text: str, limit: int = LIMIT) -> list[str]:
    chunks, buf = [], ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if len(buf) + len(line) > limit:
            chunks.append(buf)
            buf = ""
        buf += line
    if buf:
        chunks.append(buf)
    balanced, open_lang = [], None
    for chunk in chunks:
        if open_lang is not None:
            chunk = f"```{open_lang}\n" + chunk
        fences = re.findall(r"```([\w+-]*)", chunk)
        if len(fences) % 2:
            open_lang = fences[-1]
            chunk = chunk.rstrip("\n") + "\n```"
        else:
            open_lang = None
        balanced.append(chunk)
    return balanced or [""]
