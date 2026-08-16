"""PLAN.md Phase 4.9: heterogeneous actor types, realized as discussed in
this repo's handoff/PLAN.md thread (2026-08-16) rather than as new SimPerson-
sibling classes:

  - global exogenous events -> the existing GameMaster at scope="global"
    (docs/architecture.md Part 2), unchanged;
  - an institution (DMV) -> Organization (simulator/engine/organization.py):
    an org-scoped GameMaster plus real SimPerson members, itself never an
    actor, never a speaker, never checked by Auth_Lambda;
  - automated notification -> a bare actor_type="automated" identity
    (DiscreteEventScheduler.register_automated_actor) plus a Trigger
    (simulator/engine/trigger.py) that fires a normal, Auth_Lambda-checked
    SEND_MESSAGE on its behalf once it has observed the fact it relays.

Story: a state budget event (global, affects every DMV branch) happens
alongside a DMV-internal system outage (org-scoped, DMV staff only) and a
renewal notice that reaches a subscriber only via the automated notifier --
never via a human deciding to forward it.

Run: python -m simulator.scenarios.heterogeneous_actors
"""

from __future__ import annotations

from tinytroupe.agent import TinyPerson

from simulator.agents.sim_person import SimPerson
from simulator.engine.game_master import GameMaster
from simulator.engine.organization import Organization
from simulator.engine.scheduler import DiscreteEventScheduler
from simulator.engine.trigger import Trigger
from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.validator import EpistemicValidator, evidence_only_policy


def build_scenario() -> tuple[WorldState, KnowledgeLedger, DiscreteEventScheduler, Organization]:
    TinyPerson.clear_agents()
    world = WorldState()
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger)
    # Institutions/automated systems require a processed record, never belief
    # alone (docs/architecture.md's own example for Auth_Lambda pluggability).
    validator.register_policy("automated", "assertion", evidence_only_policy)

    agent_ids = ["clerk_alice", "clerk_bob", "resident_carol"]
    agents = {aid: SimPerson(aid, aid.replace("_", " ").title(), shares_with=[]) for aid in agent_ids}
    for aid in agent_ids:
        world.register_agent(aid)

    scheduler = DiscreteEventScheduler(world, ledger, validator, agents)
    scheduler.register_automated_actor("dmv_auto_notify")

    dmv = Organization("dmv", world, scheduler)
    dmv.add_member(agents["clerk_alice"])
    dmv.add_member(agents["clerk_bob"])

    global_gm = GameMaster("global", world, scheduler)
    global_gm.originate(
        event_id="exo-budget", timestamp=0.0, fact_id="F-BUDGET",
        content="the state legislature cut the DMV's operating budget by 8%",
        visibility=("clerk_alice", "clerk_bob"),
    )

    dmv.gm.originate(
        event_id="dmv-exo-outage", timestamp=2.0, fact_id="F-OUTAGE",
        content="DMV's records system will be offline for maintenance this weekend",
        visibility=("clerk_alice", "clerk_bob"),  # resident_carol is not a member: never sees this
    )

    # The renewal fact is observed directly by the automated identity itself
    # (e.g. a record system reading it off a database, mode=record_access in
    # spirit -- not yet a distinct KnowledgeRecord.mode value, see
    # docs/architecture.md's "still not built" note on that field), not
    # relayed to it by any human.
    dmv.gm.originate(
        event_id="dmv-exo-renewal", timestamp=1.0, fact_id="F-RENEWAL",
        content="resident_carol's vehicle registration renewal is due",
        visibility=("dmv_auto_notify",),
    )

    def notify_effect(scheduler, at_time):
        scheduler.dispatch_action(
            "dmv_auto_notify",
            {
                "type": "SEND_MESSAGE",
                "recipient": "resident_carol",
                "claimed_facts": ["F-RENEWAL"],
                "delay": 1.0,
            },
            at_time,
            causal_parent="trigger-renewal-notify",
        )

    scheduler.register_trigger(
        Trigger(
            "trigger-renewal-notify",
            owner="dmv",
            condition=lambda world, ledger, at_time: ledger.knows("dmv_auto_notify", "F-RENEWAL", at_time),
            effect=notify_effect,
        )
    )

    return world, ledger, scheduler, dmv


def main() -> None:
    world, ledger, scheduler, dmv = build_scenario()
    scheduler.run(until=50.0)

    print(f"agents (real, decide()-capable): {sorted(scheduler.agents)}")
    print(f"dmv members: {sorted(dmv.members)}")
    print(f"world.agent_ids (includes the automated identity): {sorted(world.agent_ids)}")
    print()

    print(f"clerk_alice knows F-BUDGET (global): {ledger.knows('clerk_alice', 'F-BUDGET', 50.0)}")
    print(f"clerk_alice knows F-OUTAGE (dmv-scoped): {ledger.knows('clerk_alice', 'F-OUTAGE', 50.0)}")
    print(
        "resident_carol knows F-OUTAGE (should be False -- not a DMV member): "
        f"{ledger.knows('resident_carol', 'F-OUTAGE', 50.0)}"
    )
    print(
        "resident_carol knows F-RENEWAL (via the automated notifier, no human forwarded it): "
        f"{ledger.knows('resident_carol', 'F-RENEWAL', 50.0)}"
    )
    print()

    sent = [e for e in world.event_log if e.event_type == "EMAIL_SENT"]
    print(f"EMAIL_SENT events: {[(e.actors, e.affected_entities, e.facts) for e in sent]}")


if __name__ == "__main__":
    main()
