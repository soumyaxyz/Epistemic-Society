"""KnowledgeLedger: the materialized K_i(t) view. See docs/architecture.md.

K_i(t) != M_i(t): this ledger is the engine's ground truth of what agent i has
been exposed to, independent of any agent's own (LLM-driven) recall/memory.
"""

from __future__ import annotations

from collections import defaultdict

from simulator.epistemics.provenance import KnowledgeRecord


class KnowledgeLedger:
    def __init__(self) -> None:
        self._records: dict[str, list[KnowledgeRecord]] = defaultdict(list)

    def observe(self, record: KnowledgeRecord) -> None:
        self._records[record.agent_id].append(record)

    def knows(self, agent_id: str, fact_id: str, at_time: float) -> bool:
        return any(
            r.fact_id == fact_id and r.learned_at <= at_time
            for r in self._records[agent_id]
        )

    def K(self, agent_id: str, at_time: float) -> set[str]:
        """The materialized K_i(t): every fact agent_id has observed by at_time."""
        return {r.fact_id for r in self._records[agent_id] if r.learned_at <= at_time}

    def provenance(self, agent_id: str, fact_id: str) -> KnowledgeRecord | None:
        """The earliest record explaining how/when agent_id first learned fact_id."""
        candidates = [r for r in self._records[agent_id] if r.fact_id == fact_id]
        if not candidates:
            return None
        return min(candidates, key=lambda r: r.learned_at)

    def history(self, agent_id: str, fact_id: str) -> list[KnowledgeRecord]:
        """Every time agent_id observed fact_id (e.g. heard it from multiple sources)."""
        return sorted(
            (r for r in self._records[agent_id] if r.fact_id == fact_id),
            key=lambda r: r.learned_at,
        )
