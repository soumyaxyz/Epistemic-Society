"""Typographic conventions of the medium: what the sender's mail client does to quotes, dashes and ellipses.

A convention belongs to the world (era, client software, organization), never to the writer: a plain-text client
of 2001 sends straight quotes and double hyphens, a 2026 client with autocorrect sends curly quotes and em dashes.
The scenario sets it (generation.writing.typography, optionally per organization in writing.typography_by_org);
both writers' text goes through it, so the convention a writer model happens to prefer never reaches the mail.

  quotes    ascii (' and ") | curly (‘ ’ “ ”) | as_written
  dashes    ascii (-- for an em dash, - for an en dash) | unicode (— and –) | as_written
  ellipsis  ascii (...) | unicode (…) | as_written

Only the sender's own text is typeset: everything from the first quote header on (a quoted or forwarded message)
keeps the convention its own sender's client gave it. Absent a setting, text is left as written.
"""

from __future__ import annotations

import re

from simulator.channels.email import _QUOTE_HEADER as _HEADER

_DQ = re.compile(r'"([^"\n]*)"')


def _ascii_quotes(s: str) -> str:
    return s.translate({0x2018: "'", 0x2019: "'", 0x201A: "'", 0x201B: "'", 0x201C: '"', 0x201D: '"',
                        0x201E: '"', 0x2032: "'", 0x2033: '"'})


def _curly_quotes(s: str) -> str:
    s = _ascii_quotes(s)
    s = _DQ.sub(lambda m: "“" + m.group(1) + "”", s)
    s = s.replace('"', "”")
    s = re.sub(r"(?<=\w)'", "’", s)  # apostrophes and closing single quotes
    s = re.sub(r"(^|[\s(\[{“])'", lambda m: m.group(1) + "‘", s)
    return s.replace("'", "’")


def _ascii_dashes(s: str) -> str:
    return s.replace("—", "--").replace("–", "-").replace("―", "--")


def _unicode_dashes(s: str) -> str:
    s = _ascii_dashes(s)
    s = re.sub(r"(?<=\S) ?--(?!-) ?(?=\S)", "—", s)
    return re.sub(r"(?<=\d)-(?=\d)", "–", s)


def typeset_own(text: str, conv: dict | None) -> str:
    """`text` with the convention applied to the text before the first quote header."""
    if not conv or not text:
        return text
    m = _HEADER.search(text)
    own, rest = (text[: m.start()], text[m.start():]) if m else (text, "")
    q, d, e = conv.get("quotes"), conv.get("dashes"), conv.get("ellipsis")
    for k, v, ok in (("quotes", q, "curly"), ("dashes", d, "unicode"), ("ellipsis", e, "unicode")):
        if v not in (None, "as_written", "ascii", ok):
            raise ValueError(f"typography.{k}: unknown convention {v!r}")
    if q == "ascii":
        own = _ascii_quotes(own)
    elif q == "curly":
        own = _curly_quotes(own)
    if d == "ascii":
        own = _ascii_dashes(own)
    elif d == "unicode":
        own = _unicode_dashes(own)
    if e == "ascii":
        own = own.replace("…", "...")
    elif e == "unicode":
        own = re.sub(r"(?<!\.)\.\.\.(?!\.)", "…", own)
    return own + rest
