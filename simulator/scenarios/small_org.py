"""Phase 3 step 2: small deterministic scenario, scaled up (PLAN.md, docs/architecture.md).

14 agents, 2 organizations, role-based reporting lines, still email-only,
still rule-based (no LLM) — this step is about scale and structure, not
about the LLM policy (that's already done, step 4). Reuses the exact same
engine as simulator/scenarios/smoke_test.py; only the scenario data (agents,
sharing graph, facts) is bigger.

Organizations:
  Helios Lab (project "Kestrel"):    alice_pi, ben_sr, cara_res, dan_res,
                                      eve_student, mia_res, fay_admin
  Nimbus Robotics (project "Falcon"): gus_pi, hana_sr, ivan_res, jill_res,
                                      kim_student, noah_res, leo_admin

Reporting structure (one-directional, no cycles — same discipline as
smoke_test.py's two chains, kept simple enough to reason about and test):
  researchers/students -> their own org's PI and senior researcher
  admins               -> their own org's PI only
  Helios's senior researcher (ben_sr) -> Nimbus's senior researcher (hana_sr)
    (one-way cross-org channel; not reciprocated, so Nimbus facts never
    reach Helios through this scenario — deliberate asymmetry, useful later
    for "who could have known X" queries across the org boundary)
  PIs absorb; they don't forward onward.

Run: python -m simulator.scenarios.small_org [--llm]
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
from simulator.evaluation.grounding_checker import check_grounding
from simulator.tracking.export import ground_truth_export

# (agent_id, fact_id, content, discovered_at)
DISCOVERIES: list[tuple[str, str, str, float]] = [
    # Helios Lab / Kestrel
    ("cara_res", "F1", "Kestrel prototype passed the stress test", 0.0),
    ("cara_res", "F2", "a supplier delay pushes Kestrel's hardware by 2 weeks", 8.0),
    ("dan_res", "F3", "the Kestrel dataset has a labeling error in 8% of samples", 4.0),
    ("eve_student", "F4", "a promising baseline result for the Kestrel ablation", 12.0),
    ("mia_res", "F5", "Kestrel's power draw exceeds spec by 12%", 16.0),
    ("ben_sr", "F6", "the NSF program officer wants a Kestrel progress call next week", 20.0),
    ("fay_admin", "F7", "the Helios Lab travel budget is frozen until Q3", 6.0),
    ("alice_pi", "F8", "Helios Lab's renewal grant was approved", 2.0),
    # Nimbus Robotics / Falcon
    ("ivan_res", "F9", "Falcon's gripper mechanism failed durability testing", 1.0),
    ("jill_res", "F10", "a new actuator vendor quoted 20% lower cost for Falcon", 10.0),
    ("noah_res", "F11", "Falcon's firmware has a race condition under high load", 14.0),
    ("kim_student", "F12", "Falcon's demo video got positive feedback from the review board", 18.0),
    ("hana_sr", "F13", "Nimbus's IP counsel flagged a patent conflict with a competitor", 22.0),
    ("leo_admin", "F14", "Nimbus's office lease renewal terms changed", 5.0),
    ("gus_pi", "F15", "Nimbus secured a follow-on contract with a new client", 3.0),
]

SHARES_WITH: dict[str, list[str]] = {
    # Helios Lab
    "cara_res": ["alice_pi", "ben_sr"],
    "dan_res": ["alice_pi", "ben_sr"],
    "eve_student": ["ben_sr"],
    "mia_res": ["alice_pi", "ben_sr"],
    "ben_sr": ["hana_sr"],
    "fay_admin": ["alice_pi"],
    "alice_pi": [],
    # Nimbus Robotics
    "ivan_res": ["gus_pi", "hana_sr"],
    "jill_res": ["gus_pi", "hana_sr"],
    "kim_student": ["hana_sr"],
    "noah_res": ["gus_pi", "hana_sr"],
    "hana_sr": [],
    "leo_admin": ["gus_pi"],
    "gus_pi": [],
}

HELIOS_AGENTS = {"alice_pi", "ben_sr", "cara_res", "dan_res", "eve_student", "mia_res", "fay_admin"}
NIMBUS_AGENTS = {"gus_pi", "hana_sr", "ivan_res", "jill_res", "kim_student", "noah_res", "leo_admin"}


def build_scenario(use_llm: bool = False) -> tuple[WorldState, KnowledgeLedger, DiscreteEventScheduler]:
    TinyPerson.clear_agents()  # see smoke_test.py for why this is needed

    world = WorldState()
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger)

    fact_catalog = {fact_id: content for _, fact_id, content, _ in DISCOVERIES}

    agents = {
        agent_id: SimPerson(
            agent_id,
            agent_id.replace("_", " ").title(),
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
    scheduler.run(until=200)

    print(f"agents: {len(world.agent_ids)}  facts: {len(world.claims)}  events: {len(world.event_log)}")
    by_type: dict[str, int] = {}
    for e in world.event_log:
        by_type[e.event_type] = by_type.get(e.event_type, 0) + 1
    print("event breakdown:", by_type)
    print()

    report = check_grounding(world, ledger)
    print(
        f"grounding check: {report.total_claims} claims, "
        f"{report.violating_claims} violations, "
        f"leakage rate = {report.epistemic_leakage_rate:.4f}"
    )
    for v in report.violations:
        print(f"  VIOLATION: {v}")
    print()

    # Cross-org isolation: Nimbus facts should never reach Helios (one-way channel).
    leaked = [
        (agent, fid)
        for agent in HELIOS_AGENTS
        for fid in ("F9", "F10", "F11", "F12", "F13", "F14", "F15")
        if ledger.knows(agent, fid, 200.0)
    ]
    print(
        "Cross-org isolation (no Nimbus fact should reach a Helios agent): "
        f"{'FAIL — ' + str(leaked) if leaked else 'OK, none leaked.'}"
    )

    # But the one-way channel (ben_sr -> hana_sr) should have moved Helios
    # facts into Nimbus's hana_sr.
    hana_knows = sorted(f for f in fact_catalog_ids() if ledger.knows("hana_sr", f, 200.0))
    print(f"hana_sr's K_i(200) (should include some F1-F8 via ben_sr): {hana_knows}")

    print()
    export = ground_truth_export(world, ledger, 200.0)
    print("ground-truth acquisition states H_i(200) (G_ground_truth):")
    for agent_id, facts in sorted(export["acquisition_states"].items()):
        print(f"  {agent_id:<12} H_i(200) = {facts}")


def fact_catalog_ids() -> list[str]:
    return [fact_id for _, fact_id, _, _ in DISCOVERIES]


if __name__ == "__main__":
    main()
