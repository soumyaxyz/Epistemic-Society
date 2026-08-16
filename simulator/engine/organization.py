"""Organization: a named container, not an actor.

Design discussion (2026-08-16, this repo's handoff/PLAN.md thread): "the
organization is not an agent in the sense that organization, say, DMV has
employees who are tiny persons -- the organization is just the local GM
around the tiny person." An Organization never has its own agent_id, never
calls decide(), never asserts anything, and never goes through Auth_Lambda as
a speaker -- only its member SimPersons do, exactly as they already would
without it. It bundles:

 - an org-scoped GameMaster (docs/architecture.md Part 2's org-local sub-GM,
   unchanged, reused as-is) for org-internal exogenous events (a policy
   change, a system outage) that no member caused;
 - its member agents -- real SimPersons (department staff, employees),
   registered with the scheduler exactly like any other agent;
 - bookkeeping only. Membership itself is never a route by which
   information transfers -- matching docs/architecture.md's own actor-
   taxonomy note ("membership alone never transfers information... a
   routing rule, shared record system, meeting, or notification must cause
   any transfer"). If DMV "says" something, that cashes out as some real
   dmv_clerk SimPerson sending a message, checked by Auth_Lambda exactly
   like any human's assertion -- never as the Organization itself speaking.

This is deliberately not where A_institution's "deterministic mandatory
workflow" logic lives -- that's ordinary decide() logic on the member
SimPersons (or a Trigger, simulator/engine/trigger.py, for the fully
automated case), reading whatever state the scenario gives them. Organization
itself carries no state beyond its GameMaster and member registry -- adding
speculative fields (account_state, jurisdiction, ...) ahead of a concrete
scenario that needs them would be exactly the kind of premature abstraction
this codebase's other modules have deliberately avoided (see e.g.
CommitmentLedger's C_i(t): built standalone, wired in only once something
consumes it).
"""

from __future__ import annotations

from simulator.agents.sim_person import SimPerson
from simulator.engine.game_master import GameMaster
from simulator.engine.scheduler import DiscreteEventScheduler
from simulator.engine.world import WorldState


class Organization:
    def __init__(self, name: str, world: WorldState, scheduler: DiscreteEventScheduler) -> None:
        self.name = name
        self.gm = GameMaster(scope=name, world=world, scheduler=scheduler)
        self.members: dict[str, SimPerson] = {}

    def add_member(self, agent: SimPerson) -> None:
        """Register agent as belonging to this org. Purely a membership
        record on the Organization side -- the agent itself is (and must
        already be) registered with world/scheduler exactly like any other
        agent; this confers no new visibility or authorization."""
        self.members[agent.agent_id] = agent
