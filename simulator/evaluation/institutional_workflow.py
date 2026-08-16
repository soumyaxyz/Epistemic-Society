"""E5 evaluation: institutional workflow conformance
(docs/evaluation_design.md E5, PLAN.md Phase 6) -- workflow/transition/
routing accuracy over the same scenario family as E2
(simulator/evaluation/institutional_actors.py), not epistemic-boundary
correctness. Per the manuscript: "human-like source indistinguishability is
not claimed for institutions" -- these metrics never touch behavioral
fidelity, only mechanical conformance.

Gap against the manuscript's full E5: built here are duplicate-side-effect/
idempotency (directly exercises Trigger's fire-once guarantee,
simulator/engine/trigger.py, against a full scenario rather than only
Trigger's own unit tests) and provenance completeness (every send traces
back to a real causal event, not a dangling/fabricated parent). Not built:
service-time calibration (no distributional timing model exists to
calibrate against yet -- Phase 5's territory) and cross-department leakage
(single-department scenario family, same gap noted in institutional_actors.py).
"""

from __future__ import annotations

from dataclasses import dataclass

from simulator.engine.world import WorldState


@dataclass(frozen=True)
class E5Report:
    duplicate_side_effects: int  # sends beyond the first for the same (sender, recipient, fact)
    idempotent: bool
    provenance_complete: bool  # every relevant send has a resolvable, non-null causal_parent


def evaluate_workflow_conformance(
    world: WorldState,
    sender: str = "dmv_auto_notify",
    fact_id: str = "F-RENEWAL",
) -> E5Report:
    sent = [
        e
        for e in world.event_log
        if e.event_type == "EMAIL_SENT" and e.actors == (sender,) and fact_id in e.facts
    ]
    by_recipient: dict[str, int] = {}
    for e in sent:
        for recipient in e.affected_entities:
            by_recipient[recipient] = by_recipient.get(recipient, 0) + 1
    duplicate_side_effects = sum(max(0, count - 1) for count in by_recipient.values())

    known_event_ids = {e.event_id for e in world.event_log}
    provenance_complete = all(
        e.causal_parent is not None
        and (e.causal_parent in known_event_ids or e.causal_parent.startswith("trigger-"))
        for e in sent
    )

    return E5Report(
        duplicate_side_effects=duplicate_side_effects,
        idempotent=(duplicate_side_effects == 0),
        provenance_complete=provenance_complete,
    )
