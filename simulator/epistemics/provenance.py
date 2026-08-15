"""KnowledgeRecord: one agent's observation of one fact. See docs/architecture.md."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KnowledgeRecord:
    agent_id: str
    fact_id: str
    learned_at: float
    source_event: str
    source_agent: str | None = None
    source_artifact: str | None = None
    confidence: float = 1.0
