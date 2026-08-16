"""Tests for GameMaster (PLAN.md Phase 4.7, docs/architecture.md Part 2:
"Event origination: thin global GM + org-local sub-GMs"). Exercises that an
EXOGENOUS_EVENT flows through the exact same visibility/evidence pipeline as
any agent-caused event, with no special-casing, and that two independently
scoped GameMasters never interact.
"""

from __future__ import annotations

from tinytroupe.agent import TinyPerson

from simulator.agents.sim_person import SimPerson
from simulator.engine.game_master import GameMaster
from simulator.engine.scheduler import DiscreteEventScheduler
from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.validator import EpistemicValidator


def _build(agent_ids: list[str]) -> tuple[WorldState, KnowledgeLedger, DiscreteEventScheduler]:
    TinyPerson.clear_agents()
    world = WorldState()
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger)
    agents = {aid: SimPerson(aid, aid.capitalize(), shares_with=[]) for aid in agent_ids}
    for aid in agent_ids:
        world.register_agent(aid)
    scheduler = DiscreteEventScheduler(world, ledger, validator, agents)
    return world, ledger, scheduler


def test_originate_creates_the_fact_and_an_exogenous_event():
    world, ledger, scheduler = _build(["alice", "bob"])
    gm = GameMaster("global", world, scheduler)
    gm.originate(
        event_id="exo-0",
        timestamp=10.0,
        fact_id="F1",
        content="a market shift occurred",
        visibility=("alice", "bob"),
    )
    scheduler.run(until=20.0)

    assert world.claims["F1"].content == "a market shift occurred"
    assert world.holds("F1", 10.0)
    exo_events = [e for e in world.event_log if e.event_type == "EXOGENOUS_EVENT"]
    assert len(exo_events) == 1
    assert exo_events[0].actors == ()
    assert exo_events[0].scope == "global"
    assert ledger.knows("alice", "F1", 10.0)
    assert ledger.knows("bob", "F1", 10.0)


def test_exogenous_event_has_no_source_agent():
    """source_agent=None is how the ledger represents "not caused by any
    agent" -- KnowledgeLedger.provenance must reflect that, not silently
    attribute it to whichever agent happens to be first in some list."""
    world, ledger, scheduler = _build(["alice"])
    gm = GameMaster("global", world, scheduler)
    gm.originate(
        event_id="exo-0", timestamp=0.0, fact_id="F1", content="an outage occurred",
        visibility=("alice",),
    )
    scheduler.run(until=1.0)
    record = ledger.provenance("alice", "F1")
    assert record is not None
    assert record.source_agent is None


def test_visibility_is_still_the_only_thing_that_grants_knowledge():
    """An agent not in `visibility` never learns the exogenous fact --
    GameMaster gets no special privilege to broadcast past the existing
    visibility mechanism."""
    world, ledger, scheduler = _build(["alice", "bob"])
    gm = GameMaster("global", world, scheduler)
    gm.originate(
        event_id="exo-0", timestamp=0.0, fact_id="F1", content="a funding cut was announced",
        visibility=("alice",),
    )
    scheduler.run(until=1.0)
    assert ledger.knows("alice", "F1", 1.0)
    assert not ledger.knows("bob", "F1", 1.0)


def test_org_local_game_masters_are_independent_peers():
    """Two org-scoped GMs feeding the same scheduler never reference each
    other and never collide -- distinct fact IDs, distinct scopes, distinct
    visibility sets, no shared state beyond the world/scheduler both were
    handed."""
    world, ledger, scheduler = _build(["alice_helios", "bob_nimbus"])
    helios_gm = GameMaster("helios-lab", world, scheduler)
    nimbus_gm = GameMaster("nimbus-robotics", world, scheduler)

    helios_gm.originate(
        event_id="exo-helios-0", timestamp=0.0, fact_id="F-HELIOS",
        content="Helios lost a grant", visibility=("alice_helios",),
    )
    nimbus_gm.originate(
        event_id="exo-nimbus-0", timestamp=0.0, fact_id="F-NIMBUS",
        content="Nimbus signed a new client", visibility=("bob_nimbus",),
    )
    scheduler.run(until=1.0)

    assert ledger.knows("alice_helios", "F-HELIOS", 1.0)
    assert not ledger.knows("alice_helios", "F-NIMBUS", 1.0)
    assert ledger.knows("bob_nimbus", "F-NIMBUS", 1.0)
    assert not ledger.knows("bob_nimbus", "F-HELIOS", 1.0)

    scopes = {e.scope for e in world.event_log if e.event_type == "EXOGENOUS_EVENT"}
    assert scopes == {"helios-lab", "nimbus-robotics"}


def test_agent_caused_events_have_no_scope():
    """Regression guard: adding Event.scope must not retroactively assign a
    scope to ordinary agent-caused events (email send/deliver)."""
    world, ledger, scheduler = _build(["alice", "bob"])
    agents = scheduler.agents
    agents["alice"].shares_with = ["bob"]
    gm = GameMaster("global", world, scheduler)
    gm.originate(
        event_id="exo-0", timestamp=0.0, fact_id="F1", content="news alice will share",
        visibility=("alice",),
    )
    scheduler.run(until=100.0)
    sent = [e for e in world.event_log if e.event_type == "EMAIL_SENT"]
    assert sent, "expected alice's rule-based decide() to propose sharing F1 with bob"
    assert all(e.scope is None for e in sent)
