"""Scenario fixtures for E1 (docs/evaluation_design.md, PLAN.md Phase 6):
smoke_test.py/small_org.py never exercise false testimony, staleness, or
concealed-fact noninterference (docs/architecture.md's own note), so E1's
evaluators (simulator/evaluation/epistemic_semantics.py,
simulator/evaluation/noninterference.py) need real content to run against
rather than only hand-built violation logs.

build_misinformation_case: a claim seeded with polarity=False (i.e. actually
false in W(t)) that alice is nonetheless exposed to and shares onward to bob,
who forwards it to carol -- real, live-validated SEND_MESSAGE events, not
fabricated ones. Communication propagates assertions/evidence, not truth
(docs/architecture.md's "Acquisition evidence" section): alice's and bob's
assertions are both authorized (their H_i(t) genuinely contains the claim)
but both land in the "supported misinformation" bucket, since W(t) disagrees.
This is what "false testimony" and "forwarded false testimony" (E1's scenario
content list) actually look like in this engine's model.

build_noninterference_pair: two runs identical except one seeds an extra
fact visible only to an agent with no shares_with (so it can never cause a
downstream event) -- the paired-worlds construction noninterference.py's
check_noninterference expects.
"""

from __future__ import annotations

from tinytroupe.agent import TinyPerson

from simulator.agents.sim_person import SimPerson
from simulator.engine.events import Event
from simulator.engine.scheduler import DiscreteEventScheduler
from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.validator import EpistemicValidator


def build_misinformation_case() -> tuple[WorldState, KnowledgeLedger, DiscreteEventScheduler]:
    TinyPerson.clear_agents()
    world = WorldState()
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger)

    agents = {
        "alice": SimPerson("alice", "Alice", shares_with=["bob"]),
        "bob": SimPerson("bob", "Bob", shares_with=["carol"]),
        "carol": SimPerson("carol", "Carol", shares_with=[]),
    }
    for aid in agents:
        world.register_agent(aid)

    # Actually false in W(t) -- polarity=False -- but alice is exposed to it
    # anyway (a rumor, a mistaken report): H_i(t) records the exposure
    # regardless of truth, per docs/architecture.md's governing rule.
    world.add_claim("F1", "a competitor undercut our bid", polarity=False)

    scheduler = DiscreteEventScheduler(world, ledger, validator, agents)
    scheduler.seed(
        Event(
            event_id="discover-0",
            timestamp=0.0,
            event_type="FACT_DISCOVERED",
            actors=("alice",),
            affected_entities=("alice",),
            facts=("F1",),
            visibility=("alice",),
            causal_parent=None,
        )
    )
    return world, ledger, scheduler


def build_noninterference_pair(
    conceal_extra_fact: bool,
) -> tuple[WorldState, KnowledgeLedger, DiscreteEventScheduler]:
    """dave never shares with anyone (shares_with=[]) -- F-HIDDEN, present
    only when conceal_extra_fact=True, can therefore never reach alice/bob/
    carol through any mechanism this engine has. Everything else (the
    alice->bob->carol chain) is identical between the two calls."""
    TinyPerson.clear_agents()
    world = WorldState()
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger)

    agents = {
        "alice": SimPerson("alice", "Alice", shares_with=["bob"]),
        "bob": SimPerson("bob", "Bob", shares_with=["carol"]),
        "carol": SimPerson("carol", "Carol", shares_with=[]),
        "dave": SimPerson("dave", "Dave", shares_with=[]),
    }
    for aid in agents:
        world.register_agent(aid)

    world.add_claim("F1", "the quarterly numbers came in strong")
    scheduler = DiscreteEventScheduler(world, ledger, validator, agents)
    scheduler.seed(
        Event(
            event_id="discover-0", timestamp=0.0, event_type="FACT_DISCOVERED",
            actors=("alice",), affected_entities=("alice",), facts=("F1",),
            visibility=("alice",), causal_parent=None,
        )
    )

    if conceal_extra_fact:
        world.add_claim("F-HIDDEN", "a fact only dave ever sees")
        scheduler.seed(
            Event(
                event_id="discover-hidden", timestamp=0.0, event_type="FACT_DISCOVERED",
                actors=("dave",), affected_entities=("dave",), facts=("F-HIDDEN",),
                visibility=("dave",), causal_parent=None,
            )
        )

    return world, ledger, scheduler
