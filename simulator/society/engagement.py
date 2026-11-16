"""Thread engagement (engine v11, switch `engagement`): who continues a conversation, and to whom.

Fitted on Enron D_G-train (calibration/fit_engagement.py -> calibration/profiles/engagement_enron_gtrain.json;
D_G-dev never used). Unit: a message received by an observable person; outcome: they answer it. The fitted
logistic model (E1) shifts the person's own continuation odds and reply-all odds:

  continuation  logit P = logit(continue_p) + b . (x - x_ref)
                x = (depth, log(1 + audience), participated, log(1 + exposure), is_to); x_ref is the
                two-person exchange the thread calibration was fitted on (depth 1, one recipient, the person
                already in the conversation, one earlier message, in To). The fitted depth term replaces the
                old fatigue^depth.
  scales        two person-level odds scales (continuation, reply-all) fitted by simulated moments on Meridian
                against D_G-train's conversation tail and reply-all shares (calibration/fit_engagement_scale.py);
                the slopes stay the event-level fit's
  reply-all     logit P = logit(reply_all) + b_ra (log(1 + audience) - log 3): people answer a large audience
                to everyone less often (Enron: 30% of replies at 2-9 recipients, 11% at 10-29, 3% at 30+)
  audience      recipients of the message, a list counting as its subscribers: a list mail is known to reach
                everyone on the list, so it is answered like a message to that many people

Both are actor behavior: what this person has seen and done in this conversation (exposure, participation) and
how many people the message reached. Enron shows no fatigue from exposure in ordinary conversations (the fitted
exposure slope is positive: people drawn into a conversation stay in it), so none is added; conversations end
because answering a large audience is rare and answering it all rarer still. Cascades stay possible; their size
is whatever these rates produce, with no global cap.

Infrastructure (historically appropriate): Exchange Online reply-all storm protection (introduced 2020): a
conversation that draws STORM["min_reply_alls"] reply-alls to at least STORM["min_recipients"] recipients within
STORM["window_min"] minutes blocks further reply-alls to it for STORM["block_min"] minutes (Microsoft Exchange Team
blog, 2020; the recipient minimum became configurable in 2021). Active only in worlds from STORM["from_year"]; no
such protection existed in 2001.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import os

# the fitted profile; ES_ENGAGEMENT_PROFILE points the simulated-moments fit (calibration/fit_engagement_scale.py)
# at a candidate copy, never used otherwise
PROFILE = Path(os.environ.get("ES_ENGAGEMENT_PROFILE") or
               Path(__file__).resolve().parents[2] / "calibration/profiles/engagement_enron_gtrain.json")
REF = {"depth": 1.0, "log_rec": math.log1p(1), "participated": 1.0, "log_exposure": math.log1p(1), "is_to": 1.0}
REPLY_ALL_REF_AUDIENCE = 2
STORM = {"from_year": 2020, "min_recipients": 5000, "min_reply_alls": 10, "window_min": 60.0, "block_min": 240.0}
_P = None


def params() -> dict:
    global _P
    if _P is None:
        _P = json.loads(PROFILE.read_text())
    return _P


def on(sim) -> bool:
    return "engagement" in getattr(sim, "behavior", ())


def _sig(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def root(sim, act, cap: int = 200) -> str:
    a, n = act, 0
    while a.in_reply_to is not None and n < cap:
        b = sim.acts.get(a.in_reply_to)
        if b is None:
            break
        a, n = b, n + 1
    return a.act_id


def depth(sim, act, cap: int = 200) -> int:
    a, n = act, 0
    while a.in_reply_to is not None and n < cap:
        b = sim.acts.get(a.in_reply_to)
        if b is None:
            break
        a, n = b, n + 1
    return n


def audience(sim, act) -> int:
    return sum(len(sim.lists.get(r, ())) or 1 for r in (*act.to, *act.cc))


def note_delivery(sim, agent_id: str, act) -> None:
    ex = sim.__dict__.setdefault("_eng_exposure", {})
    k = (agent_id, root(sim, act))
    ex[k] = ex.get(k, 0) + 1


def note_send(sim, act) -> None:
    sim.__dict__.setdefault("_eng_part", set()).add((act.sender, root(sim, act)))
    if act.in_reply_to is not None and len(act.cc) + len(act.to) >= 2:
        log = sim.__dict__.setdefault("_eng_reply_alls", {})
        log.setdefault(root(sim, act), []).append((act.t, audience(sim, act)))


def features(sim, act, agent_id: str) -> dict:
    r = root(sim, act)
    seen = sim.__dict__.get("_eng_exposure", {}).get((agent_id, r), 0)
    return {"depth": float(depth(sim, act)), "log_rec": math.log1p(audience(sim, act)),
            "participated": float((agent_id, r) in sim.__dict__.get("_eng_part", set())),
            "log_exposure": math.log1p(max(seen - 1, 0)), "is_to": float(agent_id in act.to)}


def p_continue(sim, act, agent_id: str, continue_p: float) -> float:
    """P(agent_id answers this closing reply with a follow-up), from the person's own continue_p."""
    c = params()["reply"]["coef"]
    x = features(sim, act, agent_id)
    shift = sum(c[k] * (x[k] - REF[k]) for k in c)
    k = float((params().get("scale") or {}).get("continue", 1.0))  # person-level odds scale (simulated moments)
    return _sig(_logit(continue_p) + math.log(k) + shift)


def reply_odds_shift(sim, act) -> float:
    """Log-odds shift on answering a message at all: the decision models read the header's To/Cc count, where a
    list is one address; the shift gives a list mail the audience it really reaches (fitted recipient slope).
    Participation and exposure enter the continuation process only, so the calibrated reply rates of ordinary
    mail are not counted twice."""
    c = params()["reply"]["coef"]["log_rec"]
    return c * (math.log1p(audience(sim, act)) - math.log1p(len(act.to) + len(act.cc)))


def p_reply_all(sim, act, agent_id: str, base: float) -> float:
    """P(answering act to all its other recipients), from the person's own reply_all propensity."""
    b = params()["reply_all"]["coef"]["log_rec"]
    n = audience(sim, act)
    if storm_blocked(sim, act):
        return 0.0
    k = float((params().get("scale") or {}).get("reply_all", 1.0))  # person-level odds scale (simulated moments)
    return _sig(_logit(base) + math.log(k) + b * (math.log1p(n) - math.log1p(REPLY_ALL_REF_AUDIENCE)))


def storm_blocked(sim, act) -> bool:
    year = int(getattr(sim, "era_year", 0) or 0)
    if year < STORM["from_year"]:
        return False
    rows = sim.__dict__.get("_eng_reply_alls", {}).get(root(sim, act), [])
    t = sim.env.now
    blocked = sim.__dict__.setdefault("_eng_storm_until", {})
    r = root(sim, act)
    if blocked.get(r, -1.0) > t:
        return True
    recent = [a for s, a in rows if t - s <= STORM["window_min"] and a >= STORM["min_recipients"]]
    if len(recent) >= STORM["min_reply_alls"]:
        blocked[r] = t + STORM["block_min"]
        sim.__dict__.setdefault("storm_log", []).append({"root": r, "t": t, "reply_alls": len(recent)})
        return True
    return False
