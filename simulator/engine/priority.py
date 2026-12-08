"""Priority, impact and acting probability: pure functions of local state.

Behavior model:

    priority(x, i, t) = importance(x) * relevance(i, x) + urgency(x, i, t)
    relevance(i, x)   = tie(i, sender) for x's category  (+)  concern overlap(i, x's topics)
    urgency(x, i, t)  = sum over commitments c in C_i(t) related to x: w_c * f(deadline_c - t)
    impact(e, i)      = severity(e) * closeness(e, i)
    closeness(e, i)   = max(scope, concerns, places, people, exposure of i's organization)

Everything is on [0, 1]; (+) is the probabilistic OR 1-(1-a)(1-b).
Importance decays with age. Urgency uses only deadlines the agent KNOWS (its
own C_i, with deadline changes read off its own H_i): epistemic coupling.
All constants are author priors (PRIORS), recorded in the run manifest.
"""

from __future__ import annotations

import math

PRIORS = {
    "thresholds": {"working": 0.15, "off_hours": 0.55, "unavailable": 0.85},
    "interrupt": {"working": 0.0, "off_hours": 0.5, "unavailable": 0.75},
    "temperature": 0.05,
    "urgency_tau_min": 24 * 60.0,
    "mail_half_life_min": 3 * 24 * 60.0,
    "intent_half_life_min": 24 * 60.0,
    "drop_after_min": 7 * 24 * 60.0,
    "drop_floor": 0.03,
    "unread_importance": 0.4,
    "reply_to_me_bonus": 0.2,
    "commitment_base": 0.1,
    "soft_reply_deadline_min": 24 * 60.0,
    "intent_impact": 0.35,
    "disrupt_impact": 0.6,
    "scope_closeness": {"world": 0.3, "nation": 0.35, "city_local": 0.6, "city_other": 0.1, "org_member": 0.6,
                        "org_other": 0.05, "team_member": 0.8, "team_other": 0.05, "personal": 1.0},
}


def p_or(a: float, b: float) -> float:
    return 1.0 - (1.0 - a) * (1.0 - b)


def clip(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def decay(age_min: float, half_life_min: float) -> float:
    return 0.5 ** (max(age_min, 0.0) / half_life_min)


def deadline_pressure(deadline: float | None, t: float, tau: float | None = None) -> float:
    """f(deadline - t): 1 once due, exp(-remaining/tau) before."""
    if deadline is None:
        return 0.0
    tau = tau or PRIORS["urgency_tau_min"]
    remaining = deadline - t
    return 1.0 if remaining <= 0 else math.exp(-remaining / tau)


def relevance(profile, sender: str | None, topics, category: str) -> float:
    tie = profile.relevance(sender, category) if sender else 0.0
    return p_or(tie, profile.concern_overlap(topics))


def priority(importance: float, rel: float, urgency: float) -> float:
    return clip(importance * rel + urgency)


def p_act(prio: float, threshold: float, temperature: float | None = None) -> float:
    """Acting is probabilistic: a logistic ramp around the mode threshold."""
    temp = temperature or PRIORS["temperature"]
    z = (prio - threshold) / temp
    if z > 40:
        return 1.0
    if z < -40:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def closeness(event: dict, profile, *, same_org: bool = False, same_team: bool = False,
              exposure: float = 0.0) -> float:
    """How close an event is to an agent: the max of scope, concern
    overlap, ties to the places affected, ties to the people affected, and
    the indirect exposure of the agent's organization (society/exposure.py)."""
    sc = PRIORS["scope_closeness"]
    scope = event.get("scope", "world")
    affected = set(event.get("affected", ()))
    if scope == "personal":
        s = sc["personal"] if profile.agent_id in affected else 0.0
    elif scope == "team":
        s = sc["team_member"] if same_team else sc["team_other"]
    elif scope == "org":
        s = sc["org_member"] if same_org else sc["org_other"]
    elif scope == "city":
        places = set(event.get("places", ()))
        s = sc["city_local"] if profile.city and profile.city in places else sc["city_other"]
    elif scope == "nation":
        s = sc["nation"]
    else:
        s = sc["world"]
    concern = profile.concern_overlap(event.get("topics", ()))
    place = 1.0 if set(event.get("places", ())) & set(profile.ties_places) else 0.0
    people = max((profile.tie(a) for a in affected if a != profile.agent_id), default=0.0)
    return max(s, concern, place, people, exposure)


def impact(event: dict, profile, **kw) -> float:
    return clip(float(event.get("severity", 0.0)) * closeness(event, profile, **kw))
