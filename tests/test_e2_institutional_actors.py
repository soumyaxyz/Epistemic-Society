"""Tests for E2 (docs/evaluation_design.md, PLAN.md Phase 6):
simulator/evaluation/institutional_actors.py against
simulator/scenarios/e2_institutional_actors.py's account_state factorial.
"""

from __future__ import annotations

import pytest

from simulator.evaluation.institutional_actors import evaluate_institutional_gate
from simulator.scenarios.e2_institutional_actors import build_scenario


@pytest.mark.parametrize("account_state", ["canceled", "expired", "trial"])
def test_gate_withholds_for_any_non_active_account_state(account_state):
    world, ledger, scheduler, dmv = build_scenario(account_state)
    scheduler.run(until=50.0)

    report = evaluate_institutional_gate(world, should_notify=False)
    assert report.actually_notified == 0
    assert report.guarded_transition_correct
    assert report.false_notifications == 0
    assert report.missed_notifications == 0


def test_gate_notifies_for_active_account_state():
    world, ledger, scheduler, dmv = build_scenario("active")
    scheduler.run(until=50.0)

    report = evaluate_institutional_gate(world, should_notify=True)
    assert report.actually_notified == 1
    assert report.guarded_transition_correct
    assert report.routing_accuracy
    assert report.false_notifications == 0
    assert report.missed_notifications == 0


def test_mutated_gate_is_caught_as_a_false_notification():
    """E2's own requirement: "deliberately mutated policies/access matrices
    verify the tests actually detect seeded faults." mutate_gate=True makes
    the trigger ignore account_state entirely -- a canceled account gets
    notified anyway, and the evaluator must flag it, not silently pass."""
    world, ledger, scheduler, dmv = build_scenario("canceled", mutate_gate=True)
    scheduler.run(until=50.0)

    report = evaluate_institutional_gate(world, should_notify=False)
    assert report.actually_notified == 1
    assert not report.guarded_transition_correct
    assert report.false_notifications == 1


def test_dmv_organization_itself_never_appears_as_a_sender():
    world, ledger, scheduler, dmv = build_scenario("active")
    scheduler.run(until=50.0)

    sent = [e for e in world.event_log if e.event_type == "EMAIL_SENT"]
    assert sent
    assert all(e.actors == ("dmv_auto_notify",) for e in sent)
    assert "dmv" not in world.agent_ids
