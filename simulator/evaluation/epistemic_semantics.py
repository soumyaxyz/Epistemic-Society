"""E1 evaluation: epistemic semantics and enforcement (docs/evaluation_design.md
E1, PLAN.md Phase 6). Replaces the old single "leakage rate" concept
(grounding_checker.py's GroundingReport, one axis) with the manuscript's real
2x2 -- epistemic support and world agreement are separate axes:

              | World-current               | World-false or stale
Locally       | grounded assertion          | supported misinformation
supported     |                              | or staleness
Unsupported   | epistemic leakage           | unsupported fabrication

UAR (unsupported-assertion rate) = #{unsupported} / #{factual assertions}
WDR (world-disagreement rate)    = #{world-disagreeing} / #{factual assertions}

Built against the live EpistemicValidator's own check() (the same mechanism
DiscreteEventScheduler.dispatch_action gates on before an event can exist),
not a re-derivation of it -- so a normal, live-gated run should show zero
unsupported assertions by construction. The "unsupported" buckets exist for
classifying a run from a future ungated channel, or (as in
tests/test_e1_epistemic_semantics.py) a hand-built log used to prove the
classifier actually works -- the same precedent grounding_checker.py's own
tests already established.

Gap against the manuscript's full E1: built here are the primary UAR/WDR
classification (this module) and hidden-state noninterference
(simulator/evaluation/noninterference.py). Not built: the flat-ledger
baseline comparison (nothing in this codebase implements the "monotone flat
fact-set ledger" strawman to compare against), the secondary metrics
(future-evidence use, temporal violations, false rejection, valid-claim
acceptance, repair success, extraction precision/recall, task completion,
communication volume, information-delivery recall), and rendered-surface-
stage reporting (nothing renders assertions to natural-language surface text
with span-to-claim alignment yet, per architecture.md's "Certified vs.
natural rendering" gap).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from simulator.engine.world import WorldState
from simulator.epistemics.belief import BeliefLedger
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.validator import EpistemicValidator

Bucket = Literal["grounded", "supported_misinformation", "epistemic_leakage", "unsupported_fabrication"]


@dataclass(frozen=True)
class AssertionClassification:
    event_id: str
    sender: str
    timestamp: float
    fact_id: str
    supported: bool
    world_current: bool
    bucket: Bucket


@dataclass(frozen=True)
class E1Report:
    classifications: tuple[AssertionClassification, ...]

    @property
    def total(self) -> int:
        return len(self.classifications)

    def count(self, bucket: Bucket) -> int:
        return sum(1 for c in self.classifications if c.bucket == bucket)

    @property
    def uar(self) -> float:
        if self.total == 0:
            return 0.0
        return (self.count("epistemic_leakage") + self.count("unsupported_fabrication")) / self.total

    @property
    def wdr(self) -> float:
        if self.total == 0:
            return 0.0
        return (self.count("supported_misinformation") + self.count("unsupported_fabrication")) / self.total


def evaluate_epistemic_semantics(
    world: WorldState,
    ledger: KnowledgeLedger,
    belief_ledger: BeliefLedger | None = None,
    sent_event_type: str = "EMAIL_SENT",
) -> E1Report:
    """Classify every factual assertion in world.event_log into the 2x2
    above. actor_type is deliberately not threaded through here -- this
    re-derives support from H_i(t)/B_i(t) alone (the default policy), the
    same choice grounding_checker.py already made, since the point is an
    independent re-check of the underlying evidence relation, not a replay
    of whichever actor_type-specific policy happened to gate the live run."""
    validator = EpistemicValidator(ledger, belief_ledger)
    classifications: list[AssertionClassification] = []
    for event in world.event_log:
        if event.event_type != sent_event_type or not event.actors:
            continue
        sender = event.actors[0]
        for fact_id in event.facts:
            ok, _ = validator.check(sender, {fact_id}, event.timestamp)
            current = world.holds(fact_id, event.timestamp)
            if ok and current:
                bucket: Bucket = "grounded"
            elif ok and not current:
                bucket = "supported_misinformation"
            elif not ok and current:
                bucket = "epistemic_leakage"
            else:
                bucket = "unsupported_fabrication"
            classifications.append(
                AssertionClassification(
                    event_id=event.event_id,
                    sender=sender,
                    timestamp=event.timestamp,
                    fact_id=fact_id,
                    supported=ok,
                    world_current=current,
                    bucket=bucket,
                )
            )
    return E1Report(tuple(classifications))
