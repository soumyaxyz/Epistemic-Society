"""Trigger: closes docs/architecture.md Part 2's own documented gap ("not yet
built: any actual scheduling/trigger cadence... no recurring/randomized event
generation yet") and is how "automated" behavior (docs/architecture.md's
A_automated) is realized -- not as a new actor class, but as a condition/
effect rule with no agency of its own.

Design discussion (2026-08-16, this repo's handoff/PLAN.md thread): a Trigger
is not an actor. It never calls decide(), never enters the per-agent
activation loop DiscreteEventScheduler._process drives newly-known agents
through, and holds no persona/discretion. It is exactly as thin as
GameMaster -- condition checked, effect fired, done -- which is why it lives
as a sibling of GameMaster rather than of SimPerson. `owner` is bookkeeping
only (which agent id, org scope, or "global" set this up); it confers no
special authority and is never consulted by condition/effect.

Effects are ordinary callers of existing mechanisms: GameMaster.originate
(new world content) or DiscreteEventScheduler.dispatch_action (a message
send, checked through Auth_Lambda exactly like an agent-decided action --
"automated" buys no exemption from grounding, see validator.py's
evidence_only_policy). This module supplies neither; it only owns the
condition/effect pairing and the fire-once guard.

Temporal semantics: condition is evaluated at the timestamp of each event the
scheduler processes, not continuously -- there is no polling between events
in a discrete-event simulation, so "checked whenever simulation time
actually advances to a new event" is the correct and only meaningful
granularity here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from simulator.engine.scheduler import DiscreteEventScheduler
    from simulator.engine.world import WorldState
    from simulator.epistemics.knowledge import KnowledgeLedger

Condition = Callable[["WorldState", "KnowledgeLedger", float], bool]
Effect = Callable[["DiscreteEventScheduler", float], None]


@dataclass
class Trigger:
    trigger_id: str
    owner: str
    condition: Condition
    effect: Effect
    # Not exercised by anything built here -- a repeatable trigger checked
    # after every processed event would refire on each one for as long as
    # its condition keeps holding. Fine for a one-shot automated action
    # (the only case built/tested); a genuinely recurring trigger needs its
    # own re-arm condition (e.g. clearing the fact that satisfied it), which
    # is the caller's responsibility, not this class's.
    repeatable: bool = False
    _fired: bool = field(default=False, init=False, repr=False)

    def maybe_fire(
        self,
        scheduler: "DiscreteEventScheduler",
        world: "WorldState",
        ledger: "KnowledgeLedger",
        at_time: float,
    ) -> bool:
        if self._fired and not self.repeatable:
            return False
        if not self.condition(world, ledger, at_time):
            return False
        # Marked fired *before* calling effect, not after: effect() typically
        # calls dispatch_action, which recursively calls scheduler._process
        # for the sender's own observation of its send -- and _process
        # checks every registered trigger again at the end of every event it
        # handles. Setting the flag first is what stops that recursive check
        # from re-satisfying this same condition and firing a second time
        # from inside the first firing's own cascade.
        self._fired = True
        self.effect(scheduler, at_time)
        return True
