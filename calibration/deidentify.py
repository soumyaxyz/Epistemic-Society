"""Shared deidentification/slot-extraction used by both build_rag_index.py
and build_lora_data.py (PLAN.md Phase 5.5/5.6). Both need the same
"replace factual spans with typed placeholders" transform per
docs/persona_distillation_plan.md's RAG/LoRA sections, so it lives once here.

Scope limitation, documented rather than hidden (2026-09-06): this is
regex-based slot substitution for emails, dates, money, and digit runs --
not full named-entity redaction of person/company names, which would need
a real NER model (spaCy, etc.) not currently wired into this pipeline.
Adequate to demonstrate the typed-placeholder mechanism the manuscript
requires; a real release would need a stronger redaction pass before any
of this left the controlled environment, per persona_distillation_plan.md's
"audited for exact copying... names, addresses, dates" release-gate note.
"""

from __future__ import annotations

import re

_EMAIL = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
_DATE = re.compile(
    r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s*\d{0,4})\b",
    re.IGNORECASE,
)
_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?(?:million|billion|k|m|b)?\b", re.IGNORECASE)
_DIGITS = re.compile(r"\b\d{3,}\b")

_URGENT_WORDS = re.compile(r"\b(urgent|asap|immediately|right away|by eod|by end of day)\b", re.IGNORECASE)


def deidentify(body: str) -> tuple[str, list[str]]:
    """Returns (realization_with_placeholders, sorted distinct slot types used)."""
    slots: set[str] = set()

    def sub(pattern, token, text):
        nonlocal slots
        if pattern.search(text):
            slots.add(token)
        return pattern.sub(f"<{token}>", text)

    text = body
    text = sub(_EMAIL, "EMAIL", text)
    text = sub(_DATE, "DATE", text)
    text = sub(_MONEY, "AMOUNT", text)
    text = sub(_DIGITS, "NUMBER", text)
    return text, sorted(slots)


def infer_speech_act(body: str) -> str:
    return "question" if "?" in body else "assertion"


def infer_urgency(body: str) -> str:
    return "high" if _URGENT_WORDS.search(body) else "normal"


def infer_status(subject: str) -> str:
    return "reply" if subject.strip().lower().startswith("re:") else "initiation"
