"""Phase 3 steps 1 and 4 smoke test (PLAN.md, docs/architecture.md).

5 agents, 10 facts, email as the only channel. Rule-based by default (no
LLM). Pass --llm to use the real TinyPerson.act()-backed policy instead
(simulator/agents/sim_person.py) — requires OPENAI_BASE_URL pointed at a
running vLLM endpoint (docs/hpc_infrastructure.md, ops/hpc/).
Success criterion either way: answer, with exact provenance, "could agent i
have known fact f at time t, and if so how?"

Run: python -m simulator.scenarios.smoke_test [--llm]
"""

from __future__ import annotations

import sys

from tinytroupe.agent import TinyPerson

from simulator.agents.sim_person import SimPerson
from simulator.engine.events import Event
from simulator.engine.scheduler import DiscreteEventScheduler
from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.validator import EpistemicValidator
from simulator.tracking.export import ground_truth_export, observable_view

# (agent_id, fact_id, content, discovered_at)
DISCOVERIES: list[tuple[str, str, str, float]] = [
    ("alice", "F1", "Q3 budget was cut by 15%", 0.0),
    ("alice", "F2", "the Meridian contract slipped to next quarter", 5.0),
    ("alice", "F3", "legal flagged a compliance issue in the Meridian contract", 40.0),
    ("bob", "F4", "the vendor RFP closes Friday", 10.0),
    ("bob", "F5", "a competitor undercut our bid", 60.0),
    ("carol", "F6", "the audit is rescheduled to next month", 20.0),
    ("dave", "F7", "the server migration is delayed a week", 15.0),
    ("dave", "F8", "the migration delay is due to a licensing issue", 45.0),
    ("erin", "F9", "the new hire starts Monday", 25.0),
    ("erin", "F10", "the new hire needs badge access", 30.0),
]

# one-directional sharing relationships (chain: alice -> bob -> carol, dave -> erin)
SHARES_WITH: dict[str, list[str]] = {
    "alice": ["bob"],
    "bob": ["carol"],
    "carol": [],
    "dave": ["erin"],
    "erin": [],
}


def build_scenario(use_llm: bool = False) -> tuple[WorldState, KnowledgeLedger, DiscreteEventScheduler]:
    # TinyPerson auto-registers every instance by name into a process-global
    # registry (tinytroupe/agent/tiny_person.py _post_init -> add_agent) and
    # raises on a repeated name. Each fresh scenario build is a new
    # simulation run, so start from a clean registry rather than accumulate
    # agents across repeated calls (e.g. across pytest test functions in the
    # same process).
    TinyPerson.clear_agents()

    world = WorldState()
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger)

    # Public fact *text*, used only for prompt framing in the LLM path
    # (simulator/agents/sim_person.py) — never a substitute for K_i(t).
    fact_catalog = {fact_id: content for _, fact_id, content, _ in DISCOVERIES}

    agents = {
        agent_id: SimPerson(
            agent_id,
            agent_id.capitalize(),
            shares_with=recipients,
            use_llm=use_llm,
            fact_catalog=fact_catalog,
        )
        for agent_id, recipients in SHARES_WITH.items()
    }
    for agent_id in agents:
        world.register_agent(agent_id)

    for _, fact_id, content, _ in DISCOVERIES:
        world.add_claim(fact_id, content)

    scheduler = DiscreteEventScheduler(world, ledger, validator, agents)

    for i, (agent_id, fact_id, _content, t) in enumerate(DISCOVERIES):
        scheduler.seed(
            Event(
                event_id=f"discover-{i}",
                timestamp=t,
                event_type="FACT_DISCOVERED",
                actors=(agent_id,),
                affected_entities=(agent_id,),
                facts=(fact_id,),
                visibility=(agent_id,),
                causal_parent=None,
            )
        )

    return world, ledger, scheduler


def main() -> None:
    use_llm = "--llm" in sys.argv[1:]
    world, ledger, scheduler = build_scenario(use_llm=use_llm)
    print(f"policy: {'LLM (TinyPerson.act)' if use_llm else 'rule-based'}")
    scheduler.run(until=300)

    print(f"agents: {len(world.agent_ids)}  facts: {len(world.claims)}  events: {len(world.event_log)}")
    by_type: dict[str, int] = {}
    for e in world.event_log:
        by_type[e.event_type] = by_type.get(e.event_type, 0) + 1
    print("event breakdown:", by_type)
    print()

    # The milestone's success criterion, answered directly from the ledger.
    query_agent, query_fact, query_time = "carol", "F3", 300.0
    record = ledger.provenance(query_agent, query_fact)
    if record is None:
        print(f"Could {query_agent} have known {query_fact} by t={query_time}? NO — never observed it.")
    else:
        print(
            f"Could {query_agent} have known {query_fact} by t={query_time}? "
            f"YES — first learned at t={record.learned_at} via event {record.source_event!r} "
            f"(source_agent={record.source_agent})."
        )
        history = ledger.history(query_agent, query_fact)
        if len(history) > 1:
            print(f"  (observed {len(history)} times total: "
                  f"{[(r.learned_at, r.source_event) for r in history]})")

    print()
    dave_knows_f3 = ledger.knows("dave", "F3", 300.0)
    print(f"Sanity check — could dave have known F3 (no path from alice's chain to dave)? "
          f"{'YES (bug)' if dave_knows_f3 else 'NO, correctly isolated.'}")

    print()
    print("carol's observable view (D_observable):")
    view = observable_view(world, "carol", 300.0)
    for e in view["events"]:
        print(f"  t={e['timestamp']:>5} {e['event_type']:<16} facts={e['facts']}")

    export = ground_truth_export(world, ledger, 300.0)
    print()
    print("ground-truth acquisition states H_i(300) (G_ground_truth):")
    for agent_id, facts in export["acquisition_states"].items():
        print(f"  {agent_id:<6} H_i(300) = {facts}")


if __name__ == "__main__":
    main()
