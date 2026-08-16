"""Automated grounding checker (PLAN.md Phase 3 step 3).

Standalone and reusable — takes any completed WorldState + KnowledgeLedger
from any scenario and mechanically re-verifies, after the fact, that every
communicated fact traces back to the sender's permitted K_i(t) at send time.

This exists on top of (not instead of) the live EpistemicValidator gate that
already runs during a simulation (simulator/engine/scheduler.py calls
validate_or_reject before any send event is created, so a leaking run
should be impossible to produce in the first place). The point of a
separate, standalone checker is that "epistemic fidelity" becomes something
you can run against a completed log independent of trusting that the live
gate worked — e.g. against logs from a future channel that doesn't route
through the same gate, or as a regression check in CI. Also the source of
the Epistemic Leakage Rate metric named in docs/evaluation_design.md's
Layer 2 (structural evaluation).
"""

from __future__ import annotations

from dataclasses import dataclass

from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.validator import EpistemicValidator


@dataclass(frozen=True)
class GroundingViolation:
    event_id: str
    sender: str
    timestamp: float
    invalid_facts: tuple[str, ...]


@dataclass(frozen=True)
class GroundingReport:
    total_claims: int
    violating_claims: int
    violations: tuple[GroundingViolation, ...]

    @property
    def epistemic_leakage_rate(self) -> float:
        """docs/evaluation_design.md Layer 2: violating claims / all claims."""
        if self.total_claims == 0:
            return 0.0
        return self.violating_claims / self.total_claims

    @property
    def is_fully_grounded(self) -> bool:
        return self.violating_claims == 0


def check_grounding(
    world: WorldState,
    ledger: KnowledgeLedger,
    sent_event_type: str = "EMAIL_SENT",
) -> GroundingReport:
    """Re-verify every sender's claim against the ledger, independent of
    whatever gated it live. sent_event_type identifies the "a claim was
    made" event kind for the channel in use (only email exists so far)."""
    validator = EpistemicValidator(ledger)
    violations: list[GroundingViolation] = []
    total_claims = 0
    violating_claims = 0

    for event in world.event_log:
        if event.event_type != sent_event_type:
            continue
        if not event.actors or not event.facts:
            continue

        sender = event.actors[0]
        total_claims += 1
        ok, invalid = validator.check(sender, set(event.facts), event.timestamp)
        if not ok:
            violating_claims += 1
            violations.append(
                GroundingViolation(
                    event_id=event.event_id,
                    sender=sender,
                    timestamp=event.timestamp,
                    invalid_facts=tuple(sorted(invalid)),
                )
            )

    return GroundingReport(
        total_claims=total_claims,
        violating_claims=violating_claims,
        violations=tuple(violations),
    )
