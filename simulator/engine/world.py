"""WorldState W(t): objective ground truth, append-only *except* fluent
supersession (which closes, never erases, a version). See docs/architecture.md
Part 1 ("Versioned world truth and canonical claims") for the target formalism
this implements, and Part 4's gap table for what this replaces: the old
`Fact(fact_id, content: str)` was permanent, unstructured, and always true by
construction -- indistinguishable from a claim that could never be false,
retracted, or superseded. `Fluent`/`Claim` below exist so 4.2's H_i(t)/K_i*(t)
split has something with real polarity and a real truth relation to check
against, instead of a bag of strings assumed true.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

from simulator.engine.events import Event

WORLD_GENESIS = "world_genesis"


@dataclass(frozen=True)
class Fluent:
    """f^k = <id, q, v, [t_from, t_to), e_origin>. One versioned value of
    world attribute `q`. `t_to=None` means this version is still current --
    superseding it (WorldState.supersede) closes it at the new version's
    t_from but never deletes it; historical versions stay queryable."""

    id: str
    q: str
    v: object
    t_from: float
    e_origin: str
    t_to: float | None = None


@dataclass(frozen=True)
class Claim:
    """c = <id, predicate, arguments, polarity, I_c, modality>. A structured
    proposition an actor can acquire evidence about, assert, or have
    authorized -- not a bare fact ID with a content string. `content` is a
    human-readable rendering used only for LLM prompt framing (see
    simulator/agents/sim_person.py's fact_catalog) -- never evidence of
    truth or acquisition on its own."""

    id: str
    predicate: str
    args: tuple[str, ...]
    content: str
    polarity: bool = True
    valid_from: float = 0.0
    valid_to: float | None = None
    modality: str = "assertion"
    # Engine metadata (simulator/engine/simulation.py). None of it is
    # evidence: it describes the claim for priority, rendering and export.
    #   topics/category: the shared scenario taxonomy (concern overlap,
    #     relationship relevance per event category);
    #   kind: fact | personal | plan | decision | opinion | deliverable |
    #     notice | meeting | misreading;
    #   protected: a protected-fact label (Paper 2), or None;
    #   origin_agent: the agent that originated the claim, if any;
    #   effect: a structured side effect a holder can act on, e.g.
    #     {"deadline": {"task": "T1", "due": <minutes>}};
    #   seq: registration order, used to order versions of one predicate.
    topics: tuple[str, ...] = ()
    category: str = "routine"
    kind: str = "fact"
    protected: str | None = None
    origin_agent: str | None = None
    effect: dict | None = None
    seq: int = 0


class WorldState:
    def __init__(self) -> None:
        self.claims: dict[str, Claim] = {}
        self.fluents: dict[str, list[Fluent]] = defaultdict(list)
        self.agent_ids: set[str] = set()
        self.event_log: list[Event] = []

    def add_claim(
        self,
        claim_id: str,
        content: str,
        *,
        predicate: str | None = None,
        args: tuple[str, ...] = (),
        polarity: bool = True,
        modality: str = "assertion",
        t_from: float = 0.0,
        e_origin: str = WORLD_GENESIS,
        topics: tuple[str, ...] = (),
        category: str = "routine",
        kind: str = "fact",
        protected: str | None = None,
        origin_agent: str | None = None,
        effect: dict | None = None,
    ) -> None:
        """Register a new claim and the fluent version it makes true in
        W(t) from `t_from` onward. Defaults (`t_from=0.0`,
        `e_origin=WORLD_GENESIS`) suit claims that hold from the start of
        the simulation, which agents merely learn about later via their own
        events -- the common case for hand-authored scenario content. A
        claim introduced mid-run by an agent-independent cause should go
        through GameMaster.originate (simulator/engine/game_master.py)
        instead, which supplies the real event's timestamp/id here."""
        if claim_id in self.claims:
            raise ValueError(f"claim {claim_id} already exists in world state")
        self.claims[claim_id] = Claim(
            id=claim_id,
            predicate=predicate or claim_id,
            args=args,
            content=content,
            polarity=polarity,
            valid_from=t_from,
            modality=modality,
            topics=tuple(topics),
            category=category,
            kind=kind,
            protected=protected,
            origin_agent=origin_agent,
            effect=effect,
            seq=len(self.claims),
        )
        self.fluents[claim_id].append(
            Fluent(id=claim_id, q=predicate or claim_id, v=(args, polarity), t_from=t_from, e_origin=e_origin)
        )

    def supersede(
        self, claim_id: str, new_content: str, *, args: tuple[str, ...] = (), polarity: bool = True,
        modality: str = "assertion", t_from: float, e_origin: str,
    ) -> None:
        """Close the currently-open fluent version for `claim_id` at
        `t_from` (not erased -- still queryable via `history`) and open a
        new one. Used for corrections/retractions/staleness (docs/architecture.md
        Part 1's belief section) -- not yet called by any scenario, same
        status as the rest of the 4.2 split this exists to unblock."""
        versions = self.fluents[claim_id]
        current = next((f for f in versions if f.t_to is None), None)
        if current is None:
            raise ValueError(f"claim {claim_id} has no open fluent version to supersede")
        idx = versions.index(current)
        versions[idx] = replace(current, t_to=t_from)
        versions.append(
            Fluent(id=claim_id, q=current.q, v=(args, polarity), t_from=t_from, e_origin=e_origin)
        )
        self.claims[claim_id] = replace(
            self.claims[claim_id],
            content=new_content,
            args=args,
            polarity=polarity,
            modality=modality,
            valid_from=t_from,
        )

    def holds(self, claim_id: str, at_time: float) -> bool:
        """W,t |= c: is claim_id's current fluent version, as of at_time,
        polarity-true? False for an unknown claim_id, a not-yet-valid claim,
        or a claim whose current version is negative polarity."""
        for f in self.fluents.get(claim_id, []):
            if f.t_from <= at_time and (f.t_to is None or at_time < f.t_to):
                _args, polarity = f.v
                return bool(polarity)
        return False

    def history(self, claim_id: str) -> list[Fluent]:
        """Every version this claim's fluent has ever had, oldest first --
        supersession closes a version, it never deletes it."""
        return sorted(self.fluents.get(claim_id, []), key=lambda f: f.t_from)

    def register_agent(self, agent_id: str) -> None:
        self.agent_ids.add(agent_id)

    def record(self, event: Event) -> None:
        self.event_log.append(event)
