"""Tests for E5 (docs/evaluation_design.md, PLAN.md Phase 6):
simulator/evaluation/institutional_workflow.py against the same
e2_institutional_actors.py scenario family, plus a hand-built duplicate to
prove the idempotency check actually detects a real violation (the same
precedent tests/test_grounding_checker.py established).
"""

from __future__ import annotations

from simulator.engine.events import Event
from simulator.evaluation.institutional_workflow import evaluate_workflow_conformance
from simulator.scenarios.e2_institutional_actors import build_scenario


def test_a_normal_run_is_idempotent_with_complete_provenance():
    world, ledger, scheduler, dmv = build_scenario("active")
    scheduler.run(until=50.0)

    report = evaluate_workflow_conformance(world)
    assert report.duplicate_side_effects == 0
    assert report.idempotent
    assert report.provenance_complete


def test_triggers_fire_once_guard_prevents_duplicates_even_with_repeated_events():
    """Extra unrelated events processed after the trigger has already fired
    must not cause a second notification -- directly exercises Trigger's
    fire-once guard (simulator/engine/trigger.py) inside a full scenario,
    not just Trigger's own isolated unit tests."""
    world, ledger, scheduler, dmv = build_scenario("active")
    dmv.gm.originate(
        event_id="dmv-exo-unrelated-1", timestamp=10.0, fact_id="F-UNRELATED-1",
        content="an unrelated later event", visibility=("clerk_alice",),
    )
    dmv.gm.originate(
        event_id="dmv-exo-unrelated-2", timestamp=20.0, fact_id="F-UNRELATED-2",
        content="another unrelated later event", visibility=("clerk_alice",),
    )
    scheduler.run(until=50.0)

    report = evaluate_workflow_conformance(world)
    assert report.duplicate_side_effects == 0
    assert report.idempotent


def test_evaluator_actually_detects_a_hand_built_duplicate():
    world, ledger, scheduler, dmv = build_scenario("active")
    scheduler.run(until=50.0)

    # Simulate a broken workflow that fired twice for the same recipient/fact.
    world.record(
        Event(
            event_id="send-duplicate", timestamp=40.0, event_type="EMAIL_SENT",
            actors=("dmv_auto_notify",), affected_entities=("resident_carol",),
            facts=("F-RENEWAL",), visibility=("dmv_auto_notify",),
            causal_parent="trigger-renewal-notify",
        )
    )

    report = evaluate_workflow_conformance(world)
    assert report.duplicate_side_effects == 1
    assert not report.idempotent
