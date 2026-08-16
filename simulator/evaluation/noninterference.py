"""E1's hidden-state noninterference test (docs/architecture.md Part 1's
Eq. 11-12 -- View_i^r(0:t) = View_i^r'(0:t) implies Pr(a_i^r(0:t)) =
Pr(a_i^r'(0:t)) -- and docs/evaluation_design.md E1): two paired worlds
differing only in a fact concealed from some agent(s) must not cause any
OTHER agent's actions to differ, since no other agent was ever shown the
difference in the first place. Pre-disclosure divergence in action,
recipient choice, or factual reference is a failure even without an
explicit extractable leak -- this is a distinct claim from UAR/WDR
(epistemic_semantics.py), which only catches an assertion that names a
fact outright.

Scope: built against the deterministic rule-based decide() path only.
decide() is a pure function of (newly_known_facts, at_time) plus the
agent's static shares_with, so equal observation histories trivially imply
equal actions for anything rule-based -- but running the comparison
mechanically, rather than resting on that argument, is still the actual
test: it is what catches an accidental engine/scenario bug that lets some
agent observe something it shouldn't, not a restatement of why the
architecture should already guarantee it. The LLM-backed path is out of
scope here: an LLM's output isn't a pure function of its input in the sense
this exact-trace-equality check assumes, so this specific mechanism isn't
even the right test for it -- that would need a distributional comparison,
not built (docs/evaluation_design.md's E4 realization block is the
eventual home for that kind of test, not this one).
"""

from __future__ import annotations

from dataclasses import dataclass

from simulator.engine.world import WorldState


@dataclass(frozen=True)
class NoninterferenceViolation:
    agent_id: str
    trace_a: tuple
    trace_b: tuple


@dataclass(frozen=True)
class NoninterferenceReport:
    violations: tuple[NoninterferenceViolation, ...]

    @property
    def holds(self) -> bool:
        return len(self.violations) == 0


def _trace(world: WorldState, excluded_agents: frozenset[str]) -> list[tuple]:
    return [
        (e.event_type, e.actors, e.affected_entities, e.facts, e.timestamp)
        for e in world.event_log
        if not (set(e.actors) & excluded_agents)
    ]


def check_noninterference(
    world_a: WorldState,
    world_b: WorldState,
    excluded_agents: frozenset[str],
) -> NoninterferenceReport:
    """world_a/world_b are two completed runs of otherwise-identical
    scenarios differing only in a fact concealed from excluded_agents (e.g.
    visible in one run and not the other, or only to an agent entitled to
    react to it). Every event NOT caused by an excluded agent must match
    exactly between the two runs, by event_type/actors/affected_entities/
    facts/timestamp -- excluded agents are the only ones allowed to diverge,
    since only they were ever shown the differing fact."""
    trace_a = _trace(world_a, excluded_agents)
    trace_b = _trace(world_b, excluded_agents)

    violations: list[NoninterferenceViolation] = []
    if trace_a != trace_b:
        agents = {
            a
            for e in (*world_a.event_log, *world_b.event_log)
            for a in e.actors
            if a not in excluded_agents
        }
        for agent_id in sorted(agents):
            agent_trace_a = tuple(t for t in trace_a if agent_id in t[1])
            agent_trace_b = tuple(t for t in trace_b if agent_id in t[1])
            if agent_trace_a != agent_trace_b:
                violations.append(
                    NoninterferenceViolation(agent_id=agent_id, trace_a=agent_trace_a, trace_b=agent_trace_b)
                )
    return NoninterferenceReport(tuple(violations))
