"""ClaimExtractor: what does a piece of text assert? (the surface audit)

docs/architecture.md Part 0, "One extractor, two uses": the surface audit
asks a neutral reader what a rendered email asserts, and that set must be a
subset of the claims Auth_Lambda authorized for the act; otherwise the email
is regenerated, falls back to the certified template, or is dropped, and
every one of those outcomes is logged (never zero leakage through silence).

Deterministic implementation: claim ids and codenames.
 - `[#ID]` marks an asserted claim, `[?ID]` a mentioned one (the object of a
   question or request, not asserted). The template writer emits them; an
   LLM writer is instructed to keep them.
 - A codename table maps distinctive phrases (a project name, a ticket id)
   to claim ids, so a writer that names a claim without its tag is caught.
Quoted lines (">") are excluded: quoting is not asserting.

`LLMExtractor` is an adapter stub for a natural-mode extractor.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Protocol

from simulator.channels.email import unquoted

ASSERT_MARK = re.compile(r"\[#([A-Za-z0-9_.:~\-]+)\]")
MENTION_MARK = re.compile(r"\[\?([A-Za-z0-9_.:~\-]+)\]")
ANY_MARK = re.compile(r"\s?\[[#?][A-Za-z0-9_.:~\-]+\]")


def strip_markers(text: str) -> str:
    """Remove claim tags for the exported corpus (the answer key keeps them)."""
    return ANY_MARK.sub("", text)


@dataclass
class Extraction:
    asserted: set[str] = field(default_factory=set)
    mentioned: set[str] = field(default_factory=set)
    unmatched: list[str] = field(default_factory=list)  # statements matching no known claim (LLM only)


class ClaimExtractor(Protocol):
    name: str

    def extract(self, text: str) -> Extraction: ...


class MarkerExtractor:
    name = "marker"

    def __init__(self, codenames: dict[str, str] | None = None) -> None:
        self.codenames = dict(codenames or {})
        self._code_re = (
            re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(self.codenames, key=len, reverse=True)) + r")\b",
                       re.I)
            if self.codenames else None
        )

    def extract(self, text: str) -> Extraction:
        own = unquoted(text)
        out = Extraction(set(ASSERT_MARK.findall(own)), set(MENTION_MARK.findall(own)))
        if self._code_re is not None:
            lowered = {k.lower(): v for k, v in self.codenames.items()}
            # a tagged line is already accounted for by its tag; scan the rest for untagged codenames
            untagged = "\n".join(ln for ln in own.splitlines() if not ASSERT_MARK.search(ln) and not MENTION_MARK.search(ln))
            for m in self._code_re.finditer(untagged):
                cid = lowered[m.group(1).lower()]
                if cid not in out.mentioned:
                    out.asserted.add(cid)
        return out


def audit(extraction: Extraction, authorized_asserted: set[str], authorized_mentioned: set[str]) -> dict:
    """Surface audit verdict: text may assert only authorized claims, and
    mention only authorized claims or refs. Unmatched statements (an LLM
    extractor's unmapped assertions) also fail: they are unsupported."""
    extra_asserted = extraction.asserted - authorized_asserted
    extra_mentioned = extraction.mentioned - authorized_mentioned - authorized_asserted
    ok = not extra_asserted and not extra_mentioned and not extraction.unmatched
    return {"ok": ok, "extra_asserted": sorted(extra_asserted), "extra_mentioned": sorted(extra_mentioned),
            "unmatched": list(extraction.unmatched), "missing": sorted(authorized_asserted - extraction.asserted)}


class LLMExtractor:
    """Natural-mode extractor adapter (stub). Asks an OpenAI-compatible
    endpoint, as a neutral reader, which catalog claims the text asserts.
    `chat` is injected (simulator.evaluation.writer_grid.chat signature:
    (url, model, prompt, max_tokens, seed) -> {"text": ...}) so tests never
    make a live call. The catalog is the authorized set plus decoys; the
    neutral reader sees no agent state."""

    name = "llm"

    def __init__(self, url: str, model: str, catalog: Callable[[], dict[str, str]],
                 chat: Callable[..., dict] | None = None, max_tokens: int = 300) -> None:
        self.url, self.model, self.catalog, self.max_tokens = url, model, catalog, max_tokens
        if chat is None:
            from simulator.evaluation.writer_grid import chat as _chat
            chat = _chat
        self.chat = chat

    def prompt(self, text: str) -> str:
        cat = "\n".join(f"- {cid}: {content}" for cid, content in sorted(self.catalog().items()))
        return ("You are auditing an email. List which of the catalog statements the email asserts as true, "
                "and quote any other factual statement it makes that is not in the catalog.\n"
                f"Catalog:\n{cat}\n\nEmail:\n{unquoted(text)}\n\n"
                'Answer with JSON only: {"asserted": [ids], "other": [statements]}')

    def extract(self, text: str) -> Extraction:
        res = self.chat(self.url, self.model, self.prompt(text), self.max_tokens, 0)
        try:
            data = json.loads(res.get("text") or "{}")
        except json.JSONDecodeError:
            return Extraction(unmatched=["<unparseable extractor output>"])
        known = set(self.catalog())
        asserted = {c for c in data.get("asserted", []) if c in known}
        return Extraction(asserted=asserted, unmatched=[str(s) for s in data.get("other", [])])
