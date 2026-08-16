"""Unified message schema shared by every corpus parser (PLAN.md Phase 5.1,
docs/persona_distillation_plan.md pipeline step 1).

Every corpus parser (parse_enron.py, parse_apache.py, ...) converges on this
one record shape so downstream steps (role resolution, stylometry, RAG index,
LoRA data) never special-case a corpus again after this point.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal

SourceCorpus = Literal["enron", "apache"]


@dataclass(frozen=True)
class Message:
    """sender, recipients, timestamp, subject, body, thread_id, source_corpus
    is the schema mandated by persona_distillation_plan.md step 1.
    ``message_id`` is additional bookkeeping (de-duplication across mailbox
    copies, thread-root resolution) — not part of the mandated schema, never
    consumed by anything downstream of preprocessing."""

    message_id: str
    sender: str
    recipients: tuple[str, ...]
    timestamp: str  # ISO-8601, UTC
    subject: str
    body: str
    thread_id: str
    source_corpus: SourceCorpus

    def to_dict(self) -> dict:
        d = asdict(self)
        d["recipients"] = list(self.recipients)
        return d
