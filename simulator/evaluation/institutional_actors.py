"""E2 evaluation: heterogeneous institutional actors
(docs/evaluation_design.md E2, PLAN.md Phase 6) -- the epistemic-boundary
half of the E2/E5 scenario family built in
simulator/scenarios/e2_institutional_actors.py. E5's workflow/conformance
half lives in simulator/evaluation/institutional_workflow.py.

Gap against the manuscript's full E2: built here are guarded-transition
accuracy, false/missed notification, and routing accuracy over the single
subscription/account-state factorial dimension the scenario module
implements (account_state in {"active", "canceled", "expired", "trial"}).
Not built: jurisdiction/processing-delay/notification-eligibility as
*additional* independently-varied factorial dimensions (the scenario module
only has account_state to vary today), the named baselines ("monolithic
global-context LLM institution," "prompt-scoped LLM with textual policy,"
"deterministic workflow without an acquisition ledger," "full composite
actor" -- none of which exist in this codebase to compare against), and
cross-department leakage (the scenario family has only one department).
"""

from __future__ import annotations

from dataclasses import dataclass

from simulator.engine.world import WorldState


@dataclass(frozen=True)
class E2Report:
    should_notify: bool
    actually_notified: int  # count of EMAIL_SENT events from the automated identity
    guarded_transition_correct: bool
    false_notifications: int
    missed_notifications: int
    routing_accuracy: bool  # vacuously True if nothing was sent (nothing to misroute)


def evaluate_institutional_gate(
    world: WorldState,
    should_notify: bool,
    sender: str = "dmv_auto_notify",
    expected_recipient: str = "resident_carol",
) -> E2Report:
    sent = [
        e for e in world.event_log if e.event_type == "EMAIL_SENT" and e.actors == (sender,)
    ]
    actually_notified = len(sent)
    notified_at_all = actually_notified > 0

    return E2Report(
        should_notify=should_notify,
        actually_notified=actually_notified,
        guarded_transition_correct=(should_notify == notified_at_all),
        false_notifications=actually_notified if (notified_at_all and not should_notify) else 0,
        missed_notifications=1 if (should_notify and not notified_at_all) else 0,
        routing_accuracy=all(e.affected_entities == (expected_recipient,) for e in sent),
    )
