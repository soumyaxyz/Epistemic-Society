"""DecisionModel slot: act / defer / ignore / forward, channel, P(reply).

The structural policy (when, whether, to whom) is computed; text is the
writer's job. A decision model sees only a `DecisionState` built from the
agent's own local state (profile, its H/B/C-derived priority components, the
item as the agent perceives it, observable relationship counts), never the
world or other agents' ledgers: that is what keeps noninterference intact
whichever model is plugged in. Randomness is drawn by the life loop from the
agent's own seeded stream; models return probabilities.

Implementations:
 - `RuleDecision`: deterministic author rules.
 - `StatisticalDecision`: logistic P(reply) over structural features in the
   spirit of simulator/evaluation/decision_models.features, weights from JSON
   (`fit_weights` produces that JSON from decision rows).
 - `LayaDecision`: adapter for `laya.load(path).predict(state, questions)`
   with typed noul/choice/score questions (optional dependency).
 - `LLMInCharacterDecision`: adapter that asks the agent's own TinyPerson,
   in character, through think()/act().
Agents may use different models (per-agent slot assignment); one model per
run is the default.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


@dataclass
class DecisionState:
    agent_id: str
    role: str
    archetype: str
    item_kind: str  # mail | commitment | intent
    speech_act: str | None
    sender: str | None
    sender_role: str | None
    n_recipients: int
    is_to: bool
    status: str  # new | reply | forward
    hour: int
    weekday: int
    mode: str
    priority: float
    importance: float
    relevance: float
    urgency: float
    tie: float
    prior_a_to_b: int  # messages the sender sent me before
    prior_b_to_a: int  # messages I sent the sender before
    topics: tuple[str, ...] = ()
    category: str = "routine"
    severity: float = 0.0
    n_claims: int = 0
    forward_candidates: int = 0
    traits: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Decision:
    action: str  # reply | forward | ignore | defer
    p: float  # probability the action is taken (the life loop draws)
    speech_act: str | None = None  # of the reply
    channel_probs: dict[str, float] = field(default_factory=lambda: {"email": 1.0})
    urgency: float = 0.0
    model: str = ""


class DecisionModel(Protocol):
    name: str

    def respond(self, s: DecisionState) -> Decision: ...

    def channel(self, s: DecisionState, *, can_call: bool, can_chat: bool) -> dict[str, float]: ...

    def recipients(self, s: DecisionState, shortlist: list[tuple[str, float]], k: int) -> list[tuple[str, float]]: ...


REPLY_ACT = {"social": "social", "inform": "acknowledge", "propose": "accept"}


class RuleDecision:
    name = "rule"

    def respond(self, s: DecisionState) -> Decision:
        t = s.traits
        if s.speech_act == "social":
            return Decision("reply", 0.65 * t.get("responsiveness", 1.0), "social", model=self.name)
        if s.speech_act == "inform":
            if s.severity >= 0.5 and s.forward_candidates > 0:
                return Decision("forward", t.get("forward_propensity", 0.3), "inform", model=self.name)
            if s.n_claims and s.tie >= 0.5:
                return Decision("reply", 0.3, "acknowledge", model=self.name)
            return Decision("ignore", 1.0, model=self.name)
        return Decision("ignore", 1.0, model=self.name)

    def channel(self, s: DecisionState, *, can_call: bool, can_chat: bool) -> dict[str, float]:
        t = s.traits
        probs = {"email": 1.0}
        if can_call and s.urgency >= 0.7:
            probs["call"] = 0.5 + t.get("call_preference", 0.15)
        elif can_call:
            probs["call"] = t.get("call_preference", 0.15) * 0.3
        if can_chat and s.speech_act in ("question", "acknowledge", "social", "answer"):
            probs["chat"] = t.get("chat_preference", 0.2) * 2
        return _normalize(probs)

    def recipients(self, s: DecisionState, shortlist: list[tuple[str, float]], k: int) -> list[tuple[str, float]]:
        """Top-k of the relationship shortlist above a relevance floor."""
        ranked = sorted(shortlist, key=lambda x: -x[1])
        return [(a, w) for a, w in ranked if w >= 0.15][:k]


def _normalize(probs: dict[str, float]) -> dict[str, float]:
    z = sum(probs.values())
    return {k: v / z for k, v in probs.items()}


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(z, 40), -40)))


def features(s: DecisionState) -> dict[str, float]:
    """Structural features aligned with decision_models.features, computed
    from the simulator's local state instead of a real message."""
    return {"log_nrec": math.log(max(s.n_recipients, 1)), f"hour={s.hour}": 1.0, f"wd={s.weekday}": 1.0,
            f"status={s.status}": 1.0, f"act={s.speech_act}": 1.0,
            f"urg={'high' if s.urgency >= 0.5 else 'low'}": 1.0,
            "log_ab": math.log1p(s.prior_a_to_b), "log_ba": math.log1p(s.prior_b_to_a),
            "never_ab": float(s.prior_a_to_b == 0), "never_ba": float(s.prior_b_to_a == 0),
            "q": float(s.speech_act == "question"), f"sa={s.sender_role}": 1.0, f"ra={s.archetype}": 1.0,
            "tie": s.tie, "relevance": s.relevance, f"mode={s.mode}": 1.0}


def features_es_v1(s: DecisionState) -> dict[str, float]:
    """Feature set shared with the corpus side (calibration/fit_structural.py
    `es_v1_row`): only quantities both an Enron header and the simulator's
    local state carry. Questions and requests both count as `q` (a request
    asks for something; Enron has no separate request label)."""
    status = s.status if s.status in ("new", "reply", "forward") else "new"
    return {"log_nrec": math.log(max(s.n_recipients, 1)), "is_to": float(s.is_to), f"hour={s.hour}": 1.0,
            f"wd={s.weekday}": 1.0, f"status={status}": 1.0, "q": float(s.speech_act in ("question", "request")),
            "log_ab": math.log1p(s.prior_a_to_b), "log_ba": math.log1p(s.prior_b_to_a),
            "never_ab": float(s.prior_a_to_b == 0), "never_ba": float(s.prior_b_to_a == 0),
            f"ra={s.archetype}": 1.0}


FEATURE_SETS = {"corpus_v0": features, "es_v1": features_es_v1}


class StatisticalDecision(RuleDecision):
    """Logistic P(reply); forwarding and channel/recipient choice as in the
    rule model unless the weights file overrides them.

    Weights with `feature_set: es_v1` (corpus-fitted by calibration/
    fit_structural.py) score every incoming message, replies included. With
    `gate_obligations: true` the life loop also draws whether a read question
    or request is answered at all; an unanswered one is resolved with outcome
    "unanswered". `intercept_shift` is the simulated-moments correction
    stored with the calibration profile."""

    name = "statistical"

    def __init__(self, weights: dict | str | Path | None = None) -> None:
        if weights is None:
            weights = WEIGHTS_DIR / "statistical_prior.json"
        if not isinstance(weights, dict):
            weights = json.loads(Path(weights).read_text())
        self.intercept = float(weights.get("intercept", 0.0)) + float(weights.get("intercept_shift", 0.0))
        self.weights = {k: float(v) for k, v in weights.get("weights", {}).items()}
        self.source = weights.get("source", "unknown")
        self.feature_set = weights.get("feature_set", "corpus_v0")
        self.gate = bool(weights.get("gate_obligations", False))
        self._features = FEATURE_SETS[self.feature_set]

    def p_reply(self, s: DecisionState) -> float:
        z = self.intercept + sum(self.weights.get(k, 0.0) * v for k, v in self._features(s).items())
        if s.status == "new":  # reply odds act on starting a conversation; inside a thread people answer as fitted
            z += math.log(max(float(s.traits.get("reply_odds", 1.0) or 1.0), 1e-6))
        z += math.log(max(float(s.traits.get("reply_mult", 1.0) or 1.0), 1e-6))  # organization archetype draw
        return _sigmoid(z)

    def respond(self, s: DecisionState) -> Decision:
        if s.speech_act == "inform" and s.severity >= 0.5 and s.forward_candidates > 0:
            return Decision("forward", s.traits.get("forward_propensity", 0.3), "inform", model=self.name)
        if s.speech_act in ("answer", "accept", "decline", "acknowledge") and self.feature_set == "corpus_v0":
            return Decision("ignore", 1.0, model=self.name)
        return Decision("reply", self.p_reply(s), REPLY_ACT.get(s.speech_act or "", "acknowledge"), model=self.name)

    def recipients(self, s: DecisionState, shortlist: list[tuple[str, float]], k: int) -> list[tuple[str, float]]:
        return sorted(shortlist, key=lambda x: -x[1])[:k]


def fit_weights(rows: list[dict], C: float = 1.0, feature_fn=None) -> dict:
    """Fit StatisticalDecision weights from decision rows shaped like
    calibration/decisions/*.jsonl (uses decision_models.features on them, or
    `feature_fn`, e.g. calibration/fit_structural.es_v1_row).
    Returns the JSON-ready dict; the caller decides where it may be stored
    (training-isolation rules apply to corpus-derived weights)."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    if feature_fn is None:
        from simulator.evaluation.decision_models import features as feature_fn
    vec = DictVectorizer()
    X = vec.fit_transform([feature_fn(r) for r in rows])
    m = LogisticRegression(C=C, max_iter=2000).fit(X, [r["replied"] for r in rows])
    return {"source": "fit_weights", "n": len(rows), "intercept": float(m.intercept_[0]),
            "weights": {name: float(w) for name, w in zip(vec.get_feature_names_out(), m.coef_[0])}}


class LayaDecision(RuleDecision):
    """Laya adapter: `laya.load(path).predict(state, questions)` with typed
    questions. Recipient choice stays a relationship shortlist followed by a
    Laya `choice` (Laya is weak on high-cardinality choices)."""

    name = "laya"
    QUESTIONS = {
        "reply": {"type": "noul", "instructions": "Will you write a reply to this message?"},
        "urgency": {"type": "score", "instructions": "How urgent is this for you, from 0 to 1?"},
    }

    def __init__(self, path: str | None = None, agent=None) -> None:
        if agent is None:
            import laya  # optional dependency
            agent = laya.load(path) if path else laya.Router()
        self.agent = agent

    @staticmethod
    def state(s: DecisionState) -> dict:
        return {"to": "you (the recipient)" if s.is_to else "you (cc)", "from_role": s.sender_role,
                "your_role": s.role, "number_of_recipients": s.n_recipients,
                "sent": f"weekday {s.weekday} hour {s.hour}", "speech_act": s.speech_act,
                "emails_sender_sent_you_before": s.prior_a_to_b, "emails_you_sent_sender_before": s.prior_b_to_a,
                "topics": list(s.topics), "your_current_mode": s.mode}

    def respond(self, s: DecisionState) -> Decision:
        if s.speech_act in ("answer", "accept", "decline", "acknowledge"):
            return Decision("ignore", 1.0, model=self.name)
        res = self.agent.predict(self.state(s), self.QUESTIONS)["answers"]
        p = float(res["reply"]["noul"])
        return Decision("reply", p, REPLY_ACT.get(s.speech_act or "", "acknowledge"),
                        urgency=float(res.get("urgency", {}).get("score", 0.0)), model=self.name)

    def recipients(self, s: DecisionState, shortlist: list[tuple[str, float]], k: int) -> list[tuple[str, float]]:
        short = sorted(shortlist, key=lambda x: -x[1])[: max(k * 2, 4)]
        if not short:
            return []
        q = {"who": {"type": "choice", "options": [a for a, _ in short],
                     "instructions": "Who should this message go to first?"}}
        res = self.agent.predict(self.state(s), q)["answers"]["who"]
        first = res.get("choice")
        ordered = sorted(short, key=lambda x: (x[0] != first, -x[1]))
        return ordered[:k]


class LLMInCharacterDecision(RuleDecision):
    """Asks the agent's own TinyPerson, in character, whether to reply.
    Uses think()/act() like SimPerson._decide_llm; a TALK/REACH_OUT action is
    read as "reply", anything else as "ignore". Needs a configured endpoint;
    tests stub act()."""

    name = "llm_in_character"

    def __init__(self, persons: dict) -> None:
        self.persons = persons

    def respond(self, s: DecisionState) -> Decision:
        if s.speech_act in ("answer", "accept", "decline", "acknowledge"):
            return Decision("ignore", 1.0, model=self.name)
        person = self.persons[s.agent_id]
        person.think(f"I received a {s.speech_act} message from {s.sender} ({s.sender_role}) about "
                     f"{', '.join(s.topics) or 'something'}. It is {s.mode.replace('_', ' ')} for me. "
                     "If I want to answer, I will TALK to them; otherwise I will DONE.")
        results = person.act(return_actions=True) or []
        replies = [r for r in results if r.get("action", {}).get("type") in ("TALK", "REACH_OUT")]
        return Decision("reply" if replies else "ignore", 1.0, REPLY_ACT.get(s.speech_act or "", "acknowledge"),
                        model=self.name)


def make_decision_model(spec: str | dict | None, persons: dict | None = None) -> DecisionModel:
    if spec is None or spec == "rule":
        return RuleDecision()
    if isinstance(spec, str):
        spec = {"type": spec}
    kind = spec.get("type")
    if kind == "statistical":
        return StatisticalDecision(spec.get("weights"))
    if kind == "laya":
        return LayaDecision(spec.get("path"))
    if kind == "llm_in_character":
        return LLMInCharacterDecision(persons or {})
    if kind == "rule":
        return RuleDecision()
    raise ValueError(f"unknown decision model {kind!r}")
