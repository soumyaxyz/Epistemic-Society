"""BeliefLedger: B_i(t), fallible belief lineage. See docs/architecture.md
Part 1, "Memory and belief".

B_i(t) is not H_i(t) (raw acquisition, knowledge.py) and it is not M_i(t)
(retrieval -- still played informally by TinyTroupe, per architecture.md's
gap note, not formalized here). H_i(t) is what an agent was exposed to;
B_i(t) is what an agent currently believes, which can diverge from H_i(t)
in either direction -- an agent can hold a belief inferred from prior
beliefs rather than direct acquisition, or stop believing something it was
told once a correction reaches it. Belief is fallible and revisable, unlike
acquisition: corrections append new state, they never retroactively erase
what an actor previously believed, and an actor stays unaware of a
correction until it actually arrives as an event (docs/architecture.md).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

BeliefStatus = Literal["active", "stale", "contradicted", "retracted", "superseded"]


@dataclass
class Belief:
    """b = <b_id, c, beta, J, t_b, status>."""

    belief_id: str
    agent_id: str
    claim_id: str
    confidence: float
    justification: tuple[str, ...]  # evidence-record ids or prior belief_ids -- J
    formed_at: float
    status: BeliefStatus = "active"
    status_changed_at: float | None = None
    status_source_event: str | None = None


class BeliefLedger:
    def __init__(self) -> None:
        self._beliefs: dict[str, list[Belief]] = defaultdict(list)

    def form(self, belief: Belief) -> None:
        self._beliefs[belief.agent_id].append(belief)

    def belief(self, agent_id: str, belief_id: str) -> Belief | None:
        return next((b for b in self._beliefs[agent_id] if b.belief_id == belief_id), None)

    def revise(
        self, agent_id: str, belief_id: str, new_status: BeliefStatus, at_time: float, source_event: str
    ) -> None:
        """Move a belief off `active` -- stale/contradicted/retracted/
        superseded. Never deletes it: B(agent_id, t) for t before at_time
        still reports this belief as active, exactly as history requires."""
        belief = self.belief(agent_id, belief_id)
        if belief is None:
            raise ValueError(f"no belief {belief_id!r} held by {agent_id!r}")
        if belief.status != "active":
            raise ValueError(f"belief {belief_id!r} is already {belief.status!r}, not active")
        belief.status = new_status
        belief.status_changed_at = at_time
        belief.status_source_event = source_event

    @staticmethod
    def _is_active_at(belief: Belief, at_time: float) -> bool:
        if belief.formed_at > at_time:
            return False
        return belief.status == "active" or belief.status_changed_at is None or belief.status_changed_at > at_time

    def B(self, agent_id: str, at_time: float) -> set[str]:
        """The materialized B_i(t): claim ids agent_id actively believes as
        of at_time -- formed by then, and not yet revised off `active` as of
        at_time (mirrors CommitmentLedger.C's established/resolved windowing)."""
        return {b.claim_id for b in self._beliefs[agent_id] if self._is_active_at(b, at_time)}

    def current_belief(self, agent_id: str, claim_id: str, at_time: float) -> Belief | None:
        """The most recently formed still-active belief about claim_id, if
        any -- an agent can hold multiple belief_ids about the same claim
        over time (e.g. a low-confidence belief later reinforced by a
        second, independently justified one)."""
        candidates = [
            b for b in self._beliefs[agent_id] if b.claim_id == claim_id and self._is_active_at(b, at_time)
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda b: b.formed_at)
