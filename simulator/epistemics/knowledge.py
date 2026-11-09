"""KnowledgeLedger: H_i(t), the raw acquisition ledger, plus the derived
factive K_i*(t). See docs/architecture.md Part 1, "Acquisition evidence:
H_i(t), and the derived factive K_i*(t)".

H_i(t) != M_i(t): this ledger is the engine's ground truth of what agent i
has been exposed to, independent of any agent's own (LLM-driven) recall/
memory. H_i(t) != K_i*(t) either, and that's the split this module makes
real: H_i(t) is *raw acquisition* -- if Alice falsely tells Bob p, Bob
acquires evidence that Asserted(Alice, p, e); that record lands in
H_i("bob", t) regardless of whether p is true. K_i*(t) is the derived,
experimenter-facing label for *true information the actor could have
known* -- it additionally requires the world to actually agree
(WorldState.holds) at query time. EpistemicValidator (validator.py) gates
against H_i(t), never K_i*(t) -- per docs/architecture.md's Auth_Lambda,
justification is checked against raw evidence-or-belief, not a truth
filter a well-behaved liar could never satisfy anyway. K_i*(t) exists for
measurement (e.g. the world-disagreement axis of E1's UAR/WDR split,
docs/evaluation_design.md), not enforcement.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from simulator.epistemics.provenance import KnowledgeRecord

if TYPE_CHECKING:
    from simulator.engine.world import WorldState


class KnowledgeLedger:
    def __init__(self) -> None:
        self._records: dict[str, list[KnowledgeRecord]] = defaultdict(list)
        # (agent_id, fact_id) -> earliest learned_at. An index only: knows()
        # answered by scanning _records was ~90% of engine time at N=155
        # (simulator/evaluation/scale_benchmark.py profile, 2026-11-07).
        self._first: dict[tuple[str, str], float] = {}
        # (agent_id, fact_id) -> every record, in observation order. Lets the
        # engine cite the evidence that authorized an assertion without a scan.
        self._by_key: dict[tuple[str, str], list[KnowledgeRecord]] = defaultdict(list)

    def evidence(self, agent_id: str, fact_id: str, at_time: float) -> list[KnowledgeRecord]:
        """Every acquisition record agent_id holds for fact_id as of at_time:
        the J_k candidates Auth_Lambda may cite for an assertion of fact_id."""
        return [r for r in self._by_key.get((agent_id, fact_id), []) if r.learned_at <= at_time]

    def records(self, agent_id: str) -> list[KnowledgeRecord]:
        return list(self._records[agent_id])

    def observe(self, record: KnowledgeRecord) -> None:
        self._records[record.agent_id].append(record)
        key = (record.agent_id, record.fact_id)
        self._by_key[key].append(record)
        prev = self._first.get(key)
        if prev is None or record.learned_at < prev:
            self._first[key] = record.learned_at

    def knows(self, agent_id: str, fact_id: str, at_time: float) -> bool:
        """Membership in H_i(t): has agent_id acquired evidence of fact_id by
        at_time -- regardless of whether it's actually true. See K_star for
        the truth-filtered question."""
        first = self._first.get((agent_id, fact_id))
        return first is not None and first <= at_time

    def H(self, agent_id: str, at_time: float) -> set[str]:
        """The materialized H_i(t): every claim id agent_id has acquired
        evidence of by at_time, true or not. This is what EpistemicValidator
        gates against, and what today's docstrings/tests called K_i(t)
        before the H_i(t)/K_i*(t) split existed to distinguish."""
        return {r.fact_id for r in self._records[agent_id] if r.learned_at <= at_time}

    def K_star(self, agent_id: str, at_time: float, world: "WorldState") -> set[str]:
        """The derived factive K_i*(t) = {c : W,t|=c AND exists r in H_i(t):
        Supports(r, c)}: of what agent_id has acquired, only the claims the
        world *currently* still agrees with. Requires `world` because
        truth is a WorldState fact, not something the ledger tracks on its
        own -- a claim agent_id acquired evidence for can leave K_i*(t)
        later (retraction, correction) without leaving H_i(t) -- acquisition
        is permanent, factive membership is not."""
        return {claim_id for claim_id in self.H(agent_id, at_time) if world.holds(claim_id, at_time)}

    def provenance(self, agent_id: str, fact_id: str) -> KnowledgeRecord | None:
        """The earliest record explaining how/when agent_id first learned fact_id."""
        candidates = self._by_key.get((agent_id, fact_id), [])
        if not candidates:
            return None
        return min(candidates, key=lambda r: r.learned_at)

    def history(self, agent_id: str, fact_id: str) -> list[KnowledgeRecord]:
        """Every time agent_id observed fact_id (e.g. heard it from multiple sources)."""
        return sorted(self._by_key.get((agent_id, fact_id), []), key=lambda r: r.learned_at)
