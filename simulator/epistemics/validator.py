"""EpistemicValidator: claimed_facts subseteq K_i(t), or reject. See docs/architecture.md.

This is what PLAN.md Phase 3 step 3 calls the "automated grounding checker" —
the mechanism that makes the Epistemic Leakage Rate (docs/evaluation_design.md,
Layer 2) mechanically zero rather than aspirational.
"""

from __future__ import annotations

from simulator.epistemics.knowledge import KnowledgeLedger


class EpistemicLeakage(Exception):
    """Raised when an agent's proposed action claims a fact outside its K_i(t)."""

    def __init__(self, agent_id: str, invalid_facts: set[str], at_time: float) -> None:
        self.agent_id = agent_id
        self.invalid_facts = invalid_facts
        self.at_time = at_time
        super().__init__(
            f"agent {agent_id!r} claimed facts {sorted(invalid_facts)} "
            f"outside its K_i({at_time}) at t={at_time}"
        )


class EpistemicValidator:
    def __init__(self, ledger: KnowledgeLedger) -> None:
        self.ledger = ledger

    def check(
        self, agent_id: str, claimed_facts: set[str], at_time: float
    ) -> tuple[bool, set[str]]:
        known = self.ledger.K(agent_id, at_time)
        invalid = set(claimed_facts) - known
        return (len(invalid) == 0, invalid)

    def validate_or_reject(
        self, agent_id: str, claimed_facts: set[str], at_time: float
    ) -> None:
        ok, invalid = self.check(agent_id, claimed_facts, at_time)
        if not ok:
            raise EpistemicLeakage(agent_id, invalid, at_time)
