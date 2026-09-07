"""E2 evaluation: heterogeneous institutional actors
(docs/evaluation_design.md E2, PLAN.md Phase 6) -- the epistemic-boundary
half of the E2/E5 scenario family built in
simulator/scenarios/e2_institutional_actors.py. E5's workflow/conformance
half lives in simulator/evaluation/institutional_workflow.py.

Gap against the manuscript's full E2: built here are guarded-transition
accuracy, permission accuracy, false/missed notification, and routing
accuracy over the single subscription/account-state factorial dimension the
scenario module implements (account_state in {"active", "canceled",
"expired", "trial"}). Not built: jurisdiction/processing-delay/notification-
eligibility as *additional* independently-varied factorial dimensions (the
scenario module only has account_state to vary today), the named baselines
("monolithic global-context LLM institution," "prompt-scoped LLM with
textual policy," "deterministic workflow without an acquisition ledger,"
"full composite actor" -- none of which exist in this codebase to compare
against), and cross-department leakage (the scenario family has only one
department).

**Permission accuracy -- interpretive call, documented per this repo's
convention of flagging rather than hiding ambiguous terminology.** The
manuscript's Sec. 6.1 prose names a "transition, permission, and routing
accuracies" triplet, but neither `docs/evaluation_design.md`'s E2 section
nor `docs/architecture.md` gives "permission accuracy" a precise operational
definition -- the closest anchor is `docs/evaluation_design.md`'s E2 metric
list, which separately names "unauthorized reads" alongside "guarded-
transition accuracy" and "routing accuracy." This module takes "permission
accuracy" to *be* that "unauthorized reads" metric under a different name:
whether an actor's H_i(t) *access* to a permission-gated fact (docs/
architecture.md's R_ij(t) = <ell, s, I, Gamma, Z>, specifically the Gamma
entitlement component) correctly tracks its account-state entitlement --
distinct from guarded-transition accuracy (did the actor *act* on what it
knows, at the right time) and routing accuracy (did an outgoing message
*reach* the right recipient). All three now check a genuinely different
observable: knowledge acquisition, action timing, and message destination,
respectively. `simulator/scenarios/e2_institutional_actors.py` was extended
with a second fact, F-FEE-DETAIL, whose visibility (hence H_i(t)
membership) is granted to `dmv_auto_notify` only when `account_state ==
"active"` in the real gate, and unconditionally under `mutate_gate=True` --
reusing the existing seeded fault rather than adding a second one, since
"the gate is blind to account_state" is naturally read as blinding the
whole account_state-based access-control apparatus, not narrowly the
notification trigger. In this single-dimension factorial,
`permission_entitled` and `should_notify` happen to be keyed by the same
predicate, so permission accuracy and guarded-transition accuracy move
together here; they are still computed from disjoint mechanisms (a
knowledge-ledger read vs. an event-log scan of sent messages) and would
diverge once E2 grows a second, independently-varied factorial dimension
(see the still-open jurisdiction/processing-delay/notification-eligibility
gap above) or a scenario where "may act on X" and "may know X" separate.
"""

from __future__ import annotations

from dataclasses import dataclass

from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger


@dataclass(frozen=True)
class E2Report:
    should_notify: bool
    actually_notified: int  # count of EMAIL_SENT events from the automated identity
    guarded_transition_correct: bool
    false_notifications: int
    missed_notifications: int
    routing_accuracy: bool  # vacuously True if nothing was sent (nothing to misroute)
    permission_correct: bool  # H_i(t) access to the permission-gated fact matched entitlement


def evaluate_institutional_gate(
    world: WorldState,
    ledger: KnowledgeLedger,
    should_notify: bool,
    permission_entitled: bool,
    sender: str = "dmv_auto_notify",
    expected_recipient: str = "resident_carol",
    permission_fact: str = "F-FEE-DETAIL",
    at_time: float = 50.0,
) -> E2Report:
    sent = [
        e for e in world.event_log if e.event_type == "EMAIL_SENT" and e.actors == (sender,)
    ]
    actually_notified = len(sent)
    notified_at_all = actually_notified > 0

    permission_granted = ledger.knows(sender, permission_fact, at_time)

    return E2Report(
        should_notify=should_notify,
        actually_notified=actually_notified,
        guarded_transition_correct=(should_notify == notified_at_all),
        false_notifications=actually_notified if (notified_at_all and not should_notify) else 0,
        missed_notifications=1 if (should_notify and not notified_at_all) else 0,
        routing_accuracy=all(e.affected_entities == (expected_recipient,) for e in sent),
        permission_correct=(permission_granted == permission_entitled),
    )
