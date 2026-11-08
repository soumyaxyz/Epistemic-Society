"""Stdlib-only text helpers shared by the writer-grid scorers and the claim client
(which runs inside the vLLM container, where numpy/sklearn are not available)."""

from __future__ import annotations

import re

CUT = re.compile(r"(-{3,}\s*Original Message\s*-{3,}|-{3,}\s*Forwarded by|^\s*From:\s.*\n\s*(Sent|To):|^On .* wrote:\s*$)",
                 re.I | re.M)


def strip_quoted(text: str) -> str:
    m = CUT.search(text)
    if m:
        text = text[: m.start()]
    return "\n".join(l for l in text.splitlines() if not l.lstrip().startswith(">")).strip()
