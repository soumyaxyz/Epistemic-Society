"""CommitmentLedger: C_i(t), the operational-state layer. See docs/architecture.md
Part 1, "Operational state: C_i(t)" -- sibling to KnowledgeLedger (knowledge.py).

C_i(t) is behavioral *conditioning*, not a second authorization gate. H_i(t)/
Auth_Λ (knowledge.py / validator.py) remain the sole hard constraint on what
an agent may assert. This ledger only feeds policy input alongside evidence
and belief, so a policy can act differently depending on what an agent is
currently carrying (an overloaded researcher defers a low-priority forward;
an admin whose budget just froze reprioritizes) -- nothing here may reject
or authorize a communicative act. Keeping that separation sharp is the whole
point of this module existing independently of the validator.

A Commitment is not inventable any more than a fact is: establishment and
resolution each carry the event that caused them.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class Commitment:
    agent_id: str
    kind: str
    established_at: float
    source_event: str
    resolved_at: float | None = None
    resolved_by_event: str | None = None
    # Engine fields (simulator/engine/life.py). `deadline` is the deadline
    # the agent was given when the commitment was established; the deadline
    # the agent *currently knows* is derived from its own H_i(t) (a later
    # deadline-change claim for `task`), never from the world. `outcome` is
    # how it ended: done | missed | cancelled | superseded.
    commitment_id: str | None = None
    deadline: float | None = None
    task: str | None = None
    counterpart: str | None = None
    topics: tuple[str, ...] = ()
    weight: float = 0.5
    description: str = ""
    ref_act: str | None = None
    effort: int = 1
    progress: int = 0
    data: dict = field(default_factory=dict)
    outcome: str | None = None


class CommitmentLedger:
    def __init__(self) -> None:
        self._commitments: dict[str, list[Commitment]] = defaultdict(list)
        self._by_id: dict[str, Commitment] = {}

    def establish(self, commitment: Commitment) -> None:
        self._commitments[commitment.agent_id].append(commitment)
        if commitment.commitment_id is not None:
            if commitment.commitment_id in self._by_id:
                raise ValueError(f"commitment {commitment.commitment_id!r} already exists")
            self._by_id[commitment.commitment_id] = commitment

    def get(self, commitment_id: str) -> Commitment | None:
        return self._by_id.get(commitment_id)

    def all(self, agent_id: str | None = None) -> list[Commitment]:
        if agent_id is not None:
            return list(self._commitments[agent_id])
        return [c for cs in self._commitments.values() for c in cs]

    def resolve_id(self, commitment_id: str, at_time: float, source_event: str, outcome: str = "done") -> Commitment:
        """Resolve one specific commitment. Raises if it is unknown or
        already resolved, for the same reason `resolve` does."""
        c = self._by_id.get(commitment_id)
        if c is None:
            raise ValueError(f"no commitment {commitment_id!r}")
        if c.resolved_at is not None:
            raise ValueError(f"commitment {commitment_id!r} already resolved")
        c.resolved_at = at_time
        c.resolved_by_event = source_event
        c.outcome = outcome
        return c

    def resolve(self, agent_id: str, kind: str, at_time: float, source_event: str) -> None:
        """Resolve the earliest still-open commitment of `kind` for
        `agent_id`. Raises if none is open -- resolving something that was
        never established is exactly the kind of unsupported claim this
        ledger exists to rule out."""
        open_commitments = [
            c for c in self._commitments[agent_id] if c.kind == kind and c.resolved_at is None
        ]
        if not open_commitments:
            raise ValueError(f"no open {kind!r} commitment to resolve for {agent_id!r}")
        earliest = min(open_commitments, key=lambda c: c.established_at)
        earliest.resolved_at = at_time
        earliest.resolved_by_event = source_event

    def C(self, agent_id: str, at_time: float) -> list[Commitment]:
        """C_i(t): every commitment active for agent_id at at_time -- already
        established, and not yet resolved (or resolved strictly after
        at_time, mirroring KnowledgeLedger.K's <=/> time-indexing)."""
        return [
            c
            for c in self._commitments[agent_id]
            if c.established_at <= at_time
            and (c.resolved_at is None or c.resolved_at > at_time)
        ]

    def load(self, agent_id: str, at_time: float, kind: str | None = None) -> int:
        """Convenience: how many active commitments agent_id is carrying at
        at_time, optionally filtered to one `kind` (e.g. standing queue depth)."""
        active = self.C(agent_id, at_time)
        if kind is not None:
            active = [c for c in active if c.kind == kind]
        return len(active)
