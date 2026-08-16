"""Regression test for the Phase 3 step 1 smoke-test milestone (docs/architecture.md).

Not PLAN.md step 3's general-purpose "automated grounding checker" (that's a
standalone, reusable tool over any run's logs) — this is scenario-specific:
it locks in the one thing this milestone exists to prove, so it can't
silently regress.
"""

from __future__ import annotations

from simulator.epistemics.validator import EpistemicValidator
from simulator.scenarios.smoke_test import build_scenario


def run() -> tuple:
    world, ledger, scheduler = build_scenario()
    scheduler.run(until=300)
    return world, ledger


def test_scenario_scale():
    world, _ledger = run()
    assert len(world.agent_ids) == 5
    assert len(world.claims) == 10
    by_type: dict[str, int] = {}
    for e in world.event_log:
        by_type[e.event_type] = by_type.get(e.event_type, 0) + 1
    assert by_type == {"FACT_DISCOVERED": 10, "EMAIL_SENT": 10, "EMAIL_DELIVERED": 10}


def test_zero_epistemic_leakage():
    """Every EMAIL_SENT event's claimed facts were in the sender's K_i(t) at
    send time — re-verified after the fact, independent of the EpistemicValidator
    already having gated it live during the run."""
    world, ledger = run()
    validator = EpistemicValidator(ledger)
    sent_events = [e for e in world.event_log if e.event_type == "EMAIL_SENT"]
    assert sent_events, "scenario produced no EMAIL_SENT events to check"
    for e in sent_events:
        sender = e.actors[0]
        ok, invalid = validator.check(sender, set(e.facts), e.timestamp)
        assert ok, f"leakage: {sender} sent {e.facts} at t={e.timestamp}, missing {invalid}"


def test_provenance_query_answers_who_knew_what_when():
    _world, ledger = run()
    record = ledger.provenance("carol", "F3")
    assert record is not None
    assert record.learned_at == 100.0
    assert record.source_agent == "bob"


def test_epistemic_isolation_across_disconnected_chains():
    """alice->bob->carol and dave->erin never cross — dave/erin never learn
    alice/bob/carol's facts and vice versa, since no sharing edge connects them."""
    _world, ledger = run()
    for fact_id in ("F1", "F2", "F3", "F4", "F5", "F6"):
        assert not ledger.knows("dave", fact_id, 300.0)
        assert not ledger.knows("erin", fact_id, 300.0)
    for fact_id in ("F7", "F8", "F9", "F10"):
        assert not ledger.knows("alice", fact_id, 300.0)
        assert not ledger.knows("bob", fact_id, 300.0)
        assert not ledger.knows("carol", fact_id, 300.0)


def test_knowledge_is_time_indexed_not_just_eventual():
    """Carol does not know F3 before it actually reaches her — K_i(t) must be
    correct at intermediate times, not just at the end of the run."""
    _world, ledger = run()
    assert not ledger.knows("carol", "F3", 99.0)
    assert ledger.knows("carol", "F3", 100.0)
