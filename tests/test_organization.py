"""Tests for Organization (PLAN.md Phase 4.9, simulator/engine/organization.py)
-- "the organization is just the local GM around the tiny person": a named
container (an org-scoped GameMaster + member SimPersons), never an actor in
its own right. These tests prove the container carries no agency of its own
and that its GameMaster behaves exactly like any other org-local sub-GM
(docs/architecture.md Part 2), unchanged.
"""

from __future__ import annotations

from tinytroupe.agent import TinyPerson

from simulator.agents.sim_person import SimPerson
from simulator.engine.organization import Organization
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


def test_organization_has_no_agent_id_of_its_own():
    """The org itself never becomes a knower/speaker -- only its members are
    registered in world.agent_ids; "dmv" (the org name) never appears there."""
    world, ledger, scheduler = _build(["clerk_a", "clerk_b"])
    dmv = Organization("dmv", world, scheduler)
    dmv.add_member(scheduler.agents["clerk_a"])
    dmv.add_member(scheduler.agents["clerk_b"])

    assert "dmv" not in world.agent_ids
    assert "dmv" not in scheduler.actor_types
    assert set(dmv.members) == {"clerk_a", "clerk_b"}


def test_org_scoped_game_master_events_are_visible_only_to_org_members():
    """dmv.gm is exactly the existing org-local sub-GM pattern -- an
    EXOGENOUS_EVENT scoped to "dmv", visible only to agents the scenario
    actually names, unaffected by org "membership" as such."""
    world, ledger, scheduler = _build(["clerk_a", "outsider"])
    dmv = Organization("dmv", world, scheduler)
    dmv.add_member(scheduler.agents["clerk_a"])

    dmv.gm.originate(
        event_id="dmv-exo-0", timestamp=0.0, fact_id="F1",
        content="DMV's phone system will be down for maintenance",
        visibility=("clerk_a",),
    )
    scheduler.run(until=1.0)

    assert ledger.knows("clerk_a", "F1", 1.0)
    assert not ledger.knows("outsider", "F1", 1.0)
    exo = [e for e in world.event_log if e.event_type == "EXOGENOUS_EVENT"]
    assert exo and exo[0].scope == "dmv"


def test_two_organizations_are_independent_peers():
    world, ledger, scheduler = _build(["dmv_clerk", "irs_clerk"])
    dmv = Organization("dmv", world, scheduler)
    irs = Organization("irs", world, scheduler)
    dmv.add_member(scheduler.agents["dmv_clerk"])
    irs.add_member(scheduler.agents["irs_clerk"])

    dmv.gm.originate(
        event_id="dmv-exo-0", timestamp=0.0, fact_id="F-DMV",
        content="DMV policy change", visibility=("dmv_clerk",),
    )
    irs.gm.originate(
        event_id="irs-exo-0", timestamp=0.0, fact_id="F-IRS",
        content="IRS filing deadline extended", visibility=("irs_clerk",),
    )
    scheduler.run(until=1.0)

    assert ledger.knows("dmv_clerk", "F-DMV", 1.0)
    assert not ledger.knows("dmv_clerk", "F-IRS", 1.0)
    assert ledger.knows("irs_clerk", "F-IRS", 1.0)
    assert not ledger.knows("irs_clerk", "F-DMV", 1.0)


def test_member_still_asserts_as_itself_not_as_the_organization():
    """If a member sends a message, the resulting EMAIL_SENT event's actor is
    the member's own agent_id -- the Organization is never an actor and so
    can never be attributed as the sender of anything."""
    world, ledger, scheduler = _build(["dmv_clerk", "resident"])
    dmv = Organization("dmv", world, scheduler)
    clerk = scheduler.agents["dmv_clerk"]
    clerk.shares_with = ["resident"]
    dmv.add_member(clerk)

    dmv.gm.originate(
        event_id="dmv-exo-0", timestamp=0.0, fact_id="F1",
        content="registration renewal is due", visibility=("dmv_clerk",),
    )
    scheduler.run(until=100.0)

    sent = [e for e in world.event_log if e.event_type == "EMAIL_SENT"]
    assert sent, "expected dmv_clerk's rule-based decide() to propose sharing F1"
    assert all(e.actors == ("dmv_clerk",) for e in sent)
