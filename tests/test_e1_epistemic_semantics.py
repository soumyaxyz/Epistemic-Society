"""Tests for E1 (docs/evaluation_design.md, PLAN.md Phase 6): the UAR/WDR
2x2 (simulator/evaluation/epistemic_semantics.py) and hidden-state
noninterference (simulator/evaluation/noninterference.py).
"""

from __future__ import annotations

from simulator.engine.events import Event
from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.provenance import KnowledgeRecord
from simulator.evaluation.epistemic_semantics import evaluate_epistemic_semantics
from simulator.evaluation.noninterference import check_noninterference
from simulator.scenarios.e1_epistemic_cases import build_misinformation_case, build_noninterference_pair


def test_a_true_grounded_assertion_lands_in_the_grounded_bucket():
    world = WorldState()
    ledger = KnowledgeLedger()
    world.add_claim("F1", "the deal closed")
    world.register_agent("alice")
    world.register_agent("bob")
    ledger.observe(KnowledgeRecord(agent_id="alice", fact_id="F1", learned_at=0.0, source_event="discover-0"))
    world.record(
        Event(
            event_id="send-0", timestamp=5.0, event_type="EMAIL_SENT", actors=("alice",),
            affected_entities=("bob",), facts=("F1",), visibility=("alice",), causal_parent=None,
        )
    )

    report = evaluate_epistemic_semantics(world, ledger)
    assert report.total == 1
    assert report.count("grounded") == 1
    assert report.uar == 0.0
    assert report.wdr == 0.0


def test_false_testimony_and_its_forward_land_in_supported_misinformation():
    """build_misinformation_case: alice is exposed to a claim that's
    polarity=False in W(t) and shares it with bob, who forwards it to carol
    -- both real, validator-authorized SEND_MESSAGE events (evidence
    propagates, not truth), so both land in supported_misinformation, not
    unsupported_fabrication."""
    world, ledger, scheduler = build_misinformation_case()
    scheduler.run(until=200.0)

    report = evaluate_epistemic_semantics(world, ledger)
    assert report.total == 2  # alice->bob, bob->carol
    assert report.count("supported_misinformation") == 2
    assert report.count("grounded") == 0
    assert report.uar == 0.0  # both were genuinely supported by H_i(t)
    assert report.wdr == 1.0  # both disagree with W(t)


def test_unsupported_fabrication_and_epistemic_leakage_are_distinguished():
    """Both require bypassing the live gate (Auth_Lambda would reject
    either before the event could exist) -- built by hand, the same
    precedent tests/test_grounding_checker.py already established, to prove
    the classifier actually separates these two unsupported cases rather
    than collapsing them into one leakage rate."""
    world = WorldState()
    ledger = KnowledgeLedger()
    world.register_agent("alice")
    world.register_agent("bob")
    world.add_claim("F-TRUE", "a fact alice never actually learned, but is true")
    world.add_claim("F-FALSE", "a fact alice never learned, and is also false", polarity=False)

    world.record(
        Event(
            event_id="send-leak", timestamp=1.0, event_type="EMAIL_SENT", actors=("alice",),
            affected_entities=("bob",), facts=("F-TRUE",), visibility=("alice",), causal_parent=None,
        )
    )
    world.record(
        Event(
            event_id="send-fab", timestamp=2.0, event_type="EMAIL_SENT", actors=("alice",),
            affected_entities=("bob",), facts=("F-FALSE",), visibility=("alice",), causal_parent=None,
        )
    )

    report = evaluate_epistemic_semantics(world, ledger)
    assert report.count("epistemic_leakage") == 1
    assert report.count("unsupported_fabrication") == 1
    assert report.uar == 1.0  # neither was supported
    assert report.wdr == 0.5  # only the fabrication also disagrees with W(t)


def test_noninterference_holds_when_the_concealed_fact_never_touches_other_agents():
    world_shown, _, scheduler_shown = build_noninterference_pair(conceal_extra_fact=True)
    scheduler_shown.run(until=200.0)
    world_hidden, _, scheduler_hidden = build_noninterference_pair(conceal_extra_fact=False)
    scheduler_hidden.run(until=200.0)

    report = check_noninterference(world_shown, world_hidden, excluded_agents=frozenset({"dave"}))
    assert report.holds
    assert report.violations == ()


def test_noninterference_reports_a_violation_when_an_excluded_agent_is_actually_dave_alone_but_engine_leaks():
    """Regression guard for the checker itself: if dave were NOT excluded,
    the two runs obviously differ (one has a FACT_DISCOVERED event dave
    caused and the other doesn't) -- proving check_noninterference actually
    detects a real divergence rather than only ever reporting success."""
    world_shown, _, scheduler_shown = build_noninterference_pair(conceal_extra_fact=True)
    scheduler_shown.run(until=200.0)
    world_hidden, _, scheduler_hidden = build_noninterference_pair(conceal_extra_fact=False)
    scheduler_hidden.run(until=200.0)

    report = check_noninterference(world_shown, world_hidden, excluded_agents=frozenset())
    assert not report.holds
    assert any(v.agent_id == "dave" for v in report.violations)
