"""Tests for the standalone grounding checker (PLAN.md Phase 3 step 3).

Two things worth proving separately: it says OK on a clean run (agreement
with the live EpistemicValidator gate), and it actually catches a violation
when there is one — a checker that only ever reports "no violations" without
being tested against a real violation isn't proven to check anything.
"""

from __future__ import annotations

from simulator.engine.events import Event
from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.provenance import KnowledgeRecord
from simulator.evaluation.grounding_checker import check_grounding
from simulator.scenarios.smoke_test import build_scenario


def test_clean_run_has_zero_leakage():
    world, ledger, scheduler = build_scenario()
    scheduler.run(until=300)

    report = check_grounding(world, ledger)

    assert report.total_claims > 0
    assert report.violating_claims == 0
    assert report.epistemic_leakage_rate == 0.0
    assert report.is_fully_grounded
    assert report.violations == ()


def test_checker_detects_a_real_violation():
    """Build a minimal, deliberately-broken log: an EMAIL_SENT event where
    the sender claims a fact it was never given a KnowledgeRecord for."""
    world = WorldState()
    ledger = KnowledgeLedger()

    world.add_claim("F1", "a fact alice never actually learned")
    world.register_agent("alice")
    world.register_agent("bob")

    # No KnowledgeLedger.observe() call for alice/F1 — alice's K_i(t) never
    # contains F1. This send event claims it anyway.
    bad_event = Event(
        event_id="send-bad",
        timestamp=10.0,
        event_type="EMAIL_SENT",
        actors=("alice",),
        affected_entities=("bob",),
        facts=("F1",),
        visibility=("alice",),
        causal_parent=None,
    )
    world.record(bad_event)

    report = check_grounding(world, ledger)

    assert report.total_claims == 1
    assert report.violating_claims == 1
    assert report.epistemic_leakage_rate == 1.0
    assert not report.is_fully_grounded
    assert len(report.violations) == 1
    violation = report.violations[0]
    assert violation.event_id == "send-bad"
    assert violation.sender == "alice"
    assert violation.invalid_facts == ("F1",)


def test_checker_passes_a_correctly_grounded_send():
    world = WorldState()
    ledger = KnowledgeLedger()
    world.add_claim("F1", "a fact alice actually learned")
    world.register_agent("alice")
    world.register_agent("bob")

    ledger.observe(
        KnowledgeRecord(agent_id="alice", fact_id="F1", learned_at=0.0, source_event="discover-0")
    )
    good_event = Event(
        event_id="send-good",
        timestamp=10.0,
        event_type="EMAIL_SENT",
        actors=("alice",),
        affected_entities=("bob",),
        facts=("F1",),
        visibility=("alice",),
        causal_parent=None,
    )
    world.record(good_event)

    report = check_grounding(world, ledger)

    assert report.total_claims == 1
    assert report.violating_claims == 0
    assert report.is_fully_grounded
