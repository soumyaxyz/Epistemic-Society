"""Agent profile: who each agent is and what they care about.

docs/architecture.md Part 0, "Agent profile". Every field has a default; every
default is an AUTHOR PRIOR (a hand-set value, to be replaced by calibration),
listed in `AUTHOR_PRIORS` so the scenario loader can record which ones a run
actually used. Concerns, goals and relationships come from scenario authoring,
never from real people's mail.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from simulator.engine.calendar import Schedule

# Relationship-type defaults: tie weight, relevance per event category, and
# the reciprocal type. Author prior.
REL_TYPES: dict[str, dict] = {
    "family": {"weight": 0.9, "reciprocal": "family",
               "relevance": {"crisis": 1.0, "personal": 1.0, "social": 0.9, "market": 0.1, "routine": 0.2,
                             "regulatory": 0.1, "operations": 0.1}},
    "friend": {"weight": 0.7, "reciprocal": "friend",
               "relevance": {"crisis": 0.8, "personal": 0.8, "social": 0.9, "market": 0.2, "routine": 0.2,
                             "regulatory": 0.1, "operations": 0.1}},
    "manager": {"weight": 0.8, "reciprocal": "report",
                "relevance": {"crisis": 0.8, "personal": 0.2, "social": 0.3, "market": 0.7, "routine": 0.9,
                              "regulatory": 0.8, "operations": 0.8}},
    "report": {"weight": 0.7, "reciprocal": "manager",
               "relevance": {"crisis": 0.7, "personal": 0.2, "social": 0.3, "market": 0.6, "routine": 0.9,
                             "regulatory": 0.6, "operations": 0.8}},
    "colleague": {"weight": 0.6, "reciprocal": "colleague",
                  "relevance": {"crisis": 0.6, "personal": 0.2, "social": 0.4, "market": 0.6, "routine": 0.8,
                                "regulatory": 0.6, "operations": 0.7}},
    "professor": {"weight": 0.6, "reciprocal": "student",
                  "relevance": {"crisis": 0.3, "personal": 0.1, "social": 0.1, "routine": 0.8, "academic": 0.9}},
    "student": {"weight": 0.5, "reciprocal": "professor",
                "relevance": {"crisis": 0.3, "personal": 0.1, "social": 0.1, "routine": 0.7, "academic": 0.9}},
    # peers at another institution working on a shared project (grants, papers, data)
    "collaborator": {"weight": 0.6, "reciprocal": "collaborator",
                     "relevance": {"crisis": 0.4, "personal": 0.1, "social": 0.3, "routine": 0.7, "academic": 0.9,
                                   "operations": 0.4}},
    "client": {"weight": 0.6, "reciprocal": "vendor",
               "relevance": {"crisis": 0.5, "personal": 0.05, "social": 0.1, "market": 0.8, "routine": 0.7,
                             "regulatory": 0.5, "operations": 0.6}},
    "vendor": {"weight": 0.5, "reciprocal": "client",
               "relevance": {"crisis": 0.5, "personal": 0.05, "social": 0.1, "market": 0.8, "routine": 0.7,
                             "regulatory": 0.5, "operations": 0.6}},
    "regulator": {"weight": 0.5, "reciprocal": "regulated",
                  "relevance": {"crisis": 0.6, "regulatory": 1.0, "routine": 0.5, "market": 0.3}},
    "regulated": {"weight": 0.4, "reciprocal": "regulator",
                  "relevance": {"crisis": 0.6, "regulatory": 1.0, "routine": 0.5, "market": 0.3}},
    "service_provider": {"weight": 0.3, "reciprocal": "customer",
                         "relevance": {"crisis": 0.05, "personal": 0.3, "social": 0.3, "routine": 0.5}},
    "customer": {"weight": 0.3, "reciprocal": "service_provider",
                 "relevance": {"crisis": 0.05, "personal": 0.3, "social": 0.3, "routine": 0.5}},
    "institution": {"weight": 0.3, "reciprocal": "institution",
                    "relevance": {"crisis": 0.2, "routine": 0.6, "regulatory": 0.5, "market": 0.3}},
    # posting to a mailing list the agent subscribes to (the list itself never acts)
    "list": {"weight": 0.3, "reciprocal": "subscriber",
             "relevance": {"crisis": 0.6, "personal": 0.0, "social": 0.1, "market": 0.6, "routine": 0.4,
                           "regulatory": 0.5, "operations": 0.5}},
    "subscriber": {"weight": 0.1, "reciprocal": "list", "relevance": {}},
}
DEFAULT_CATEGORY_RELEVANCE = 0.3


@dataclass
class Relationship:
    other: str
    type: str = "colleague"
    weight: float | None = None
    relevance: dict[str, float] = field(default_factory=dict)

    def tie(self) -> float:
        return self.weight if self.weight is not None else REL_TYPES.get(self.type, {}).get("weight", 0.4)

    def relevance_for(self, category: str) -> float:
        if category in self.relevance:
            return self.relevance[category]
        return REL_TYPES.get(self.type, {}).get("relevance", {}).get(category, DEFAULT_CATEGORY_RELEVANCE)


@dataclass
class Traits:
    responsiveness: float = 1.0  # scales the check-in baseline
    off_hours_tolerance: float = 0.0  # lowers the off-hours threshold
    attention_budget: int = 6  # items per working check-in
    verbosity: float = 0.5
    initiation_rate: float = 0.5  # self-initiated intents per working hour
    chat_preference: float = 0.2
    call_preference: float = 0.15
    media_habit: float = 0.6  # news exposure
    forward_propensity: float = 0.3
    # thread mechanics (calibration: <profile>_threads.json; 0 keeps the legacy engine): P(a closing reply I
    # receive draws my follow-up question), P(I forward facts I understood to contacts who lack them)
    continue_p: float = 0.0
    fatigue: float = 0.85  # continuation falls by this factor per message already in the reply chain
    recipient_beta: float = 2.0  # recipient_sampling: P(choose a tie) proportional to relevance ** beta
    session_alpha: float = 0.5  # sessions: expected extra check-ins triggered by one acting check-in (branching ratio)
    session_beta_min: float = 45.0  # sessions: decay time of that excitation, minutes
    forward_rate: float = 0.0
    reply_odds: float = 1.0  # multiplies the odds of my answering new mail (thread calibration)
    reply_mult: float = 1.0  # multiplies the odds of my answering any mail (organization archetype draw)
    reply_all: float = 0.2
    cc_rate: float = 0.25  # new threads that cc a manager or colleague
    # Which known facts go into a message. "freshest": newest first, and unprompted FYIs draw only on the
    # last few days. "sampled": every fact I hold is a candidate, included with probability
    # 1 - exp(-disclosure * salience * 2^(-age / recall half-life)) and ranked by that rate; salience is the
    # fact's (scenario claims carry it; default 1), disclosure and the half-life are mine.
    claim_choice: str = "sampled"
    disclosure: float = 1.0
    recall_half_life_days: float = 7.0
    # Calibrated recipient counts (None = the hand-set per-intent counts):
    # P(k To recipients) for k = 1.. on new mail, P(k Cc) for k = 1.. given a Cc.
    n_to_dist: list[float] | None = None
    n_cc_dist: list[float] | None = None


AUTHOR_PRIORS = {
    "traits": Traits().__dict__,
    "schedule": {"work": "08:30-17:30", "sleep": "23:00-06:30", "days": "Mon-Fri"},
    "relationship_types": {k: {"weight": v["weight"], "relevance": v["relevance"]} for k, v in REL_TYPES.items()},
    "intent_mix": None,  # filled below
}

DEFAULT_INTENT_MIX = {"routine_request": 0.28, "fyi": 0.18, "question": 0.14, "social": 0.14,
                      "status_update": 0.12, "schedule_meeting": 0.08, "chat_ping": 0.06}
OFF_HOURS_INTENT_MIX = {"social": 0.7, "fyi": 0.2, "question": 0.1}
AUTHOR_PRIORS["intent_mix"] = {"working": DEFAULT_INTENT_MIX, "off_hours": OFF_HOURS_INTENT_MIX}


@dataclass
class AgentProfile:
    agent_id: str
    name: str = ""
    role: str = "staff"
    org: str | None = None
    department: str | None = None
    manager: str | None = None
    tz: str = "UTC"
    city: str | None = None
    schedule: Schedule | None = None
    concerns: dict[str, float] = field(default_factory=dict)
    relationships: dict[str, Relationship] = field(default_factory=dict)
    traits: Traits = field(default_factory=Traits)
    style: str = "neutral"
    ties_places: tuple[str, ...] = ()
    actor_type: str = "human"
    tracked: bool = False  # instrumentation only: never read by the engine's behavior
    intent_mix: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_INTENT_MIX))
    nouns: dict[str, list[str]] = field(default_factory=dict)  # topic -> work-product nouns
    group: str | None = None
    weekly_rates: list[list[float]] | None = None  # calibrated 7x24 check-in rates (local time); None = from schedule
    archetype: str | None = None  # behavioral archetype (calibration profile); decision feature ra=<archetype>
    activity: dict | None = None  # sampled personal activity (calibration.sample_activity); None = schedule modes
    society: dict | None = None  # role, style and tendencies (simulator/society); the same at any fidelity

    def __post_init__(self) -> None:
        if not self.name:
            self.name = self.agent_id.replace("_", " ").title()
        if self.schedule is None:
            self.schedule = Schedule(tz=self.tz)

    def tie(self, other: str) -> float:
        r = self.relationships.get(other)
        return r.tie() if r else 0.0

    def relevance(self, other: str, category: str) -> float:
        r = self.relationships.get(other)
        return r.tie() * r.relevance_for(category) if r else 0.0

    def concern_overlap(self, topics) -> float:
        return max((self.concerns.get(t, 0.0) for t in topics), default=0.0)

    def add_relationship(self, other: str, type: str = "colleague", weight: float | None = None,
                         relevance: dict | None = None) -> Relationship:
        r = Relationship(other, type, weight, dict(relevance or {}))
        self.relationships[other] = r
        return r


def link(a: AgentProfile, b: AgentProfile, type: str = "colleague", weight: float | None = None,
         relevance: dict | None = None) -> None:
    """Add a typed tie a->b and its reciprocal b->a (unless b already has one)."""
    a.add_relationship(b.agent_id, type, weight, relevance)
    if a.agent_id not in b.relationships:
        recip = REL_TYPES.get(type, {}).get("reciprocal", type)
        b.add_relationship(a.agent_id, recip, weight, relevance)
