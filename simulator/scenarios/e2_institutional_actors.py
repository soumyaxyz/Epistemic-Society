"""Scenario family for E2/E5 (docs/evaluation_design.md: "E2 and E5 overlap
substantially -- the manuscript treats E2 as the epistemic-boundary test and
E5 as the workflow/conformance test over the same scenario family"),
PLAN.md Phase 6.

Story: DMV's automated renewal-notifier (an actor_type="automated" identity,
Phase 4.9) should notify resident_carol that her registration is due only
if her account_state is "active" -- a real deterministic mandatory-
transition rule, per docs/architecture.md's actor-taxonomy discussion
("the organization is just the local GM around the tiny person"; the gating
logic itself lives in the Trigger's condition closure, not as a new field on
Organization/Trigger -- account_state is scenario-supplied state a closure
reads, exactly the pattern already established for Trigger's condition/
effect signature).

E2's factorial dimension (account_state in {"active", "canceled", "expired",
"trial"}) is the build_scenario parameter; only "active" should notify.
build_scenario(..., mutate_gate=True) deliberately breaks the rule (ignores
account_state entirely) -- E2's own requirement: "deliberately mutated
policies/access matrices verify the tests actually detect seeded faults."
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

AccountState = str  # "active" | "canceled" | "expired" | "trial"


def build_scenario(
    account_state: AccountState,
    mutate_gate: bool = False,
) -> tuple[WorldState, KnowledgeLedger, DiscreteEventScheduler, Organization]:
    TinyPerson.clear_agents()
    world = WorldState()
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger)
    validator.register_policy("automated", "assertion", evidence_only_policy)

    agents = {
        "clerk_alice": SimPerson("clerk_alice", "Clerk Alice", shares_with=[]),
        "resident_carol": SimPerson("resident_carol", "Resident Carol", shares_with=[]),
    }
    for aid in agents:
        world.register_agent(aid)

    scheduler = DiscreteEventScheduler(world, ledger, validator, agents)
    scheduler.register_automated_actor("dmv_auto_notify")

    dmv = Organization("dmv", world, scheduler)
    dmv.add_member(agents["clerk_alice"])

    dmv.gm.originate(
        event_id="dmv-exo-renewal", timestamp=0.0, fact_id="F-RENEWAL",
        content="resident_carol's vehicle registration renewal is due",
        visibility=("dmv_auto_notify",),
    )

    def condition(world, ledger, at_time):
        has_evidence = ledger.knows("dmv_auto_notify", "F-RENEWAL", at_time)
        if mutate_gate:
            # The seeded fault: ignore account_state entirely, notify as
            # soon as there's evidence -- E2's own requirement that the
            # evaluator must actually be able to catch this, not just pass
            # a clean run.
            return has_evidence
        return has_evidence and account_state == "active"

    def effect(scheduler, at_time):
        scheduler.dispatch_action(
            "dmv_auto_notify",
            {
                "type": "SEND_MESSAGE", "recipient": "resident_carol",
                "claimed_facts": ["F-RENEWAL"], "delay": 1.0,
            },
            at_time,
            causal_parent="trigger-renewal-notify",
        )

    scheduler.register_trigger(
        Trigger("trigger-renewal-notify", owner="dmv", condition=condition, effect=effect)
    )

    return world, ledger, scheduler, dmv
