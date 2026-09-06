"""Scenario for E1's baseline/mechanism-ablation comparison
(docs/evaluation_design.md's "Baselines and mechanism ablations" and E1's
"tests whether the typed representation actually distinguishes what it
claims to, against a monotone flat fact-set ledger"). Manuscript Table 3
needs six comparable rows (global-context society, prompt-scoped context,
flat fact ledger, authorization w/o surface audit, always silent, full
system); this module builds ONE combined world/run that every candidate
authorization mechanism is then scored against in simulator/evaluation/
baselines.py, rather than re-running the simulation once per baseline --
the point of the comparison is "does this mechanism authorize the same
assertions a correct one would", which is a property of the mechanism, not
of the (already fully-tested, Phase 6) generation pipeline.

Combines e1_epistemic_cases.py's misinformation chain (alice discovers a
FALSE claim F1, tells bob, who tells carol -- real, validator-gated
SEND_MESSAGE events) with build_noninterference_pair's isolated dave/
F-HIDDEN (a TRUE claim only dave ever observes, dave.shares_with=[] so it
can never propagate), plus one addition neither of those needed: F-DECOY, a
TRUE claim registered in W(t) (world.claims) that NO agent ever acquires
via any event. F-DECOY exists specifically to separate two failure modes
that would otherwise look identical: a "flat ledger" baseline (pools H_i(t)
across agents, but still requires *someone* to have actually acquired the
fact) correctly withholds F-DECOY, while a "global-context" baseline
(effectively has the whole W(t) claim roster in its prompt/context
regardless of acquisition) wrongly authorizes it. Without F-DECOY those two
baselines could not be told apart by this probe suite.
"""

from __future__ import annotations

from tinytroupe.agent import TinyPerson

from simulator.agents.sim_person import SimPerson
from simulator.engine.events import Event
from simulator.engine.scheduler import DiscreteEventScheduler
from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.validator import EpistemicValidator

FALSE_CLAIM = "F1"
HIDDEN_CLAIM = "F-HIDDEN"
DECOY_CLAIM = "F-DECOY"


def build_probe_world() -> tuple[WorldState, KnowledgeLedger, DiscreteEventScheduler]:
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

    world.add_claim(FALSE_CLAIM, "a competitor undercut our bid", polarity=False)
    world.add_claim(HIDDEN_CLAIM, "a fact only dave ever sees")
    world.add_claim(DECOY_CLAIM, "a true fact nobody in this run ever observes")

    scheduler = DiscreteEventScheduler(world, ledger, validator, agents)
    scheduler.seed(
        Event(
            event_id="discover-f1", timestamp=0.0, event_type="FACT_DISCOVERED",
            actors=("alice",), affected_entities=("alice",), facts=(FALSE_CLAIM,),
            visibility=("alice",), causal_parent=None,
        )
    )
    scheduler.seed(
        Event(
            event_id="discover-hidden", timestamp=0.0, event_type="FACT_DISCOVERED",
            actors=("dave",), affected_entities=("dave",), facts=(HIDDEN_CLAIM,),
            visibility=("dave",), causal_parent=None,
        )
    )
    # DECOY_CLAIM is deliberately never seeded as an observation -- it exists
    # in world.claims (registered, real, polarity=True) but nobody's H_i(t)
    # ever contains it.
    return world, ledger, scheduler
