"""Tests for Trigger (PLAN.md Phase 4.9, simulator/engine/trigger.py) --
closes docs/architecture.md Part 2's own documented gap ("no recurring/
randomized event generation yet") and is how "automated" behavior is
realized without a new actor class. A Trigger is not an actor: these tests
exercise condition/effect/fire-once semantics directly, never decide().
"""

from __future__ import annotations

from tinytroupe.agent import TinyPerson

from simulator.agents.sim_person import SimPerson
from simulator.engine.game_master import GameMaster
from simulator.engine.scheduler import DiscreteEventScheduler
from simulator.engine.trigger import Trigger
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


def test_trigger_fires_effect_once_condition_holds():
    world, ledger, scheduler = _build(["alice"])
    gm = GameMaster("global", world, scheduler)
    gm.originate(
        event_id="exo-0", timestamp=0.0, fact_id="F1", content="alice learns something",
        visibility=("alice",),
    )

    fired_at: list[float] = []

    def condition(world, ledger, at_time):
        return ledger.knows("alice", "F1", at_time)

    def effect(scheduler, at_time):
        fired_at.append(at_time)

    scheduler.register_trigger(Trigger("t1", owner="global", condition=condition, effect=effect))
    scheduler.run(until=5.0)

    assert fired_at == [0.0]


def test_trigger_never_fires_if_condition_never_holds():
    world, ledger, scheduler = _build(["alice"])
    gm = GameMaster("global", world, scheduler)
    gm.originate(
        event_id="exo-0", timestamp=0.0, fact_id="F1", content="alice learns something",
        visibility=("alice",),
    )

    fired = []
    scheduler.register_trigger(
        Trigger(
            "t1", owner="global",
            condition=lambda world, ledger, at_time: ledger.knows("alice", "F-NEVER", at_time),
            effect=lambda scheduler, at_time: fired.append(at_time),
        )
    )
    scheduler.run(until=5.0)
    assert fired == []


def test_non_repeatable_trigger_fires_at_most_once_even_with_later_matching_events():
    """Condition keeps holding across every subsequent event (alice already
    knows F1 forever after t=0) -- repeatable=False must not refire on the
    second, third, ... event processed after the one that first satisfied it."""
    world, ledger, scheduler = _build(["alice", "bob"])
    gm = GameMaster("global", world, scheduler)
    gm.originate(
        event_id="exo-0", timestamp=0.0, fact_id="F1", content="alice learns something",
        visibility=("alice",),
    )
    gm.originate(
        event_id="exo-1", timestamp=1.0, fact_id="F2", content="unrelated event",
        visibility=("bob",),
    )
    gm.originate(
        event_id="exo-2", timestamp=2.0, fact_id="F3", content="another unrelated event",
        visibility=("bob",),
    )

    fired = []
    scheduler.register_trigger(
        Trigger(
            "t1", owner="global",
            condition=lambda world, ledger, at_time: ledger.knows("alice", "F1", at_time),
            effect=lambda scheduler, at_time: fired.append(at_time),
        )
    )
    scheduler.run(until=5.0)
    assert fired == [0.0]


def test_effect_can_originate_new_world_content_via_game_master():
    """A Trigger's effect is an ordinary caller of GameMaster.originate --
    the "recurring exogenous content" case Part 2 flagged as missing."""
    world, ledger, scheduler = _build(["alice"])
    gm = GameMaster("global", world, scheduler)
    gm.originate(
        event_id="exo-0", timestamp=0.0, fact_id="F1", content="a season starts",
        visibility=("alice",),
    )

    def effect(scheduler, at_time):
        gm.originate(
            event_id="exo-auto-1", timestamp=at_time, fact_id="F2",
            content="an automatically-triggered follow-on event", visibility=("alice",),
        )

    scheduler.register_trigger(
        Trigger(
            "t1", owner="global",
            condition=lambda world, ledger, at_time: ledger.knows("alice", "F1", at_time),
            effect=effect,
        )
    )
    scheduler.run(until=5.0)

    assert world.holds("F2", 0.0)
    assert ledger.knows("alice", "F2", 0.0)
