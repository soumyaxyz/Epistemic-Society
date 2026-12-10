"""Communication styles: how a person personally handles communication, independent of their role.

A style is a centre on the tendency dimensions below; each person draws their own values around it, so two
people of one style differ. Named styles are regions of that space with a prevalence; a role can shift the
prevalence where there is evidence (ROLE_SHIFT). Every style has a complete repertoire: it starts contact,
answers, and does both through email or off-channel (call, text, in person: channel `direct`), so nobody leaves
mail with no possible response; a style only changes the odds.

Dimensions (multipliers unless noted)
  volume        how much communication the person starts
  reply         odds of answering at all (on any channel)
  latency       delay before reading and answering
  offchannel    P(a reply or a new contact goes off-channel instead of by email) [probability]
  event_gain    P(writing to contacts when news reaches them), scaled by severity [probability]
  forward       passing information on
  recipients    breadth (tilt of recipient counts; additive)
  cc            copying people
  reply_all     answering to everyone
  continuation  chasing and continuing threads
  handoff       P(passing a request or question to someone else) [probability; realized by the role]
  offhours      writing outside working hours
  bulk_open     P(opening a message that looks like bulk mail) [probability]
  other_visits  how often the person looks into the mail client's Other folder
  subscriptions how much the person signs up for (newsletters, alerts, notifications)

Writing form (multipliers; the person's side of how their email reads, crossed with the scenario's base form
for their organization or role, simulator/society/conduct.writing_cross)
  verbosity     how many words the person spends on given content (a multiplier on what the content needs)
  greeting      odds of opening with a greeting
  signoff       odds of closing with a sign-off and name
  questions     follow-up questions per message

The bulk-mail dimensions are the person's side of living with bulk mail (simulator/society/inbox.py, graymail.py). The
role's side is roles.INBOX and graymail.ROLE_LOAD; conduct.inbox_cross multiplies the two.

Normalization. The calibration profile was fitted on email from 2001, whose rates already contain the average
person's off-channel use. Styles must not move the fitted email moments: over the base prevalence, the
email-visible volume (volume x (1 - offchannel)) and email-visible reply odds (reply x (1 - offchannel)) have
geometric mean 1, every other multiplier has geometric mean 1 and the recipient tilt has mean 0 (NORM). Styles
then redistribute behavior between people. Era and role effects are not normalized: they are the claims.

Evidence: the style typology follows the email-use literature: filers and pilers, triage and reply decisions
(Whittaker & Sidner 1996, CHI; Fisher et al. 2006, CHI; Dabbish et al. 2005, CHI), who answers and how fast
(Kooti et al. 2015, WWW: Yahoo mail), checking and batching (Mark et al. 2016, CHI; Kushlev & Dunn 2015, Computers
in Human Behavior), age and channel preference (Pew Research Center, Teens and Technology 2022; Mobile Fact Sheet
2024). Prevalences and centres are author priors (E3) shaped by those findings. bulk_open: base 0.05,
between measured marketing open rates (Mailchimp benchmarks, about 21%, inflated by preview-pane and image loads
and limited to lists people joined) and click rates (about 2-3%) [E2 bounds, E3 value and per-style centres, from
0.01 for the minimal, delegating and heavy-hub styles to 0.12 for lurkers]; other_visits and subscriptions are
E3.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

WRITING = ("verbosity", "greeting", "signoff", "questions")
DIMS = ("volume", "reply", "latency", "offchannel", "event_gain", "forward", "recipients", "cc", "reply_all",
        "continuation", "handoff", "offhours", "bulk_open", "other_visits", "subscriptions") + WRITING
PROB_DIMS = {"offchannel", "event_gain", "handoff", "bulk_open"}
ADD_DIMS = {"recipients"}
BASE = {d: (0.0 if d in PROB_DIMS | ADD_DIMS else 1.0) for d in DIMS}
BASE.update(offchannel=0.10, event_gain=0.05, handoff=0.02, bulk_open=0.05)
SPREAD = 0.3  # log-scale sd of a person's multipliers around the style centre
SPREAD_P = 0.6  # logit-scale sd of a person's probabilities
SPREAD_P_DIM = {"bulk_open": 1.0}  # people differ more in what they open than in the other odds [E3]
SPREAD_ADD = 0.1
# people differ more in whether they greet and sign off than in the other multipliers (odds scale) [E3]
SPREAD_DIM = {"greeting": 0.8, "signoff": 0.8, "verbosity": 0.35}


def _s(prevalence: float, why: str, **kw) -> dict:
    c = dict(BASE)
    c.update(kw)
    return {"prevalence": prevalence, "centre": c, "why": why}


STYLES: dict[str, dict] = {
    "minimal_offchannel": _s(0.14, "barely writes; answers by phone, text or in person, rarely by email",
                             verbosity=0.6, greeting=0.7, signoff=0.6, questions=0.8,
                             volume=0.25, reply=0.9, latency=2.5, offchannel=0.7, forward=0.4, cc=0.5,
                             bulk_open=0.01, other_visits=0.4, subscriptions=0.6),
    "event_driven": _s(0.12, "quiet until something happens; then writes to the people it concerns", verbosity=1.1,
                       volume=0.3, event_gain=0.6, latency=1.5, bulk_open=0.02, other_visits=0.7),
    "offchannel_responder": _s(0.10, "reads everything, acts on it, answers by call, text or in the hallway",
                               verbosity=0.7, questions=0.8,
                               volume=0.8, offchannel=0.6, bulk_open=0.08, other_visits=1.3),
    "lurker": _s(0.10, "reads and keeps up, seldom answers, seldom starts anything", verbosity=0.9,
                 volume=0.4, reply=0.3, forward=0.5, latency=1.5, bulk_open=0.12, other_visits=1.8,
                 subscriptions=1.4),
    "steady": _s(0.20, "regular volume, answers most mail, short threads"),
    "heavy_hub": _s(0.07, "high volume, many recipients and copies, starts many threads",
                    verbosity=0.7, greeting=0.6, signoff=0.6, questions=1.3,
                    volume=2.2, reply=1.3, recipients=0.3, cc=1.5, offchannel=0.05,
                    bulk_open=0.015, other_visits=0.5, subscriptions=1.3),
    "broadcaster": _s(0.06, "passes things on to everyone who might care", verbosity=0.8, greeting=0.8,
                      forward=3.0, recipients=0.3, event_gain=0.4, volume=1.3,
                      bulk_open=0.1, other_visits=1.3, subscriptions=1.5),
    "reply_all": _s(0.04, "answers to the whole recipient list and copies freely", reply_all=3.0, cc=1.3),
    "batch_processor": _s(0.08, "checks two or three times a day and answers in clumps",
                          verbosity=1.4, greeting=1.3, signoff=1.3,
                          latency=2.2, reply=1.1, offhours=0.7, bulk_open=0.02, other_visits=1.3),
    "always_on": _s(0.04, "answers within minutes, at any hour",
                    verbosity=0.5, greeting=0.5, signoff=0.5, latency=0.35, reply=1.3, offhours=1.8,
                    offchannel=0.05, bulk_open=0.06, other_visits=2.5),
    "persistent": _s(0.04, "chases unanswered mail and keeps threads going",
                     verbosity=1.1, questions=1.4, continuation=2.2, reply=1.1),
    "delegator": _s(0.05, "hands requests and questions to someone else when it can",
                    verbosity=0.7, questions=0.8, handoff=0.45, reply=0.9,
                    bulk_open=0.01, other_visits=0.6),
}

# role family -> multiplier on a style's prevalence [E2 direction from Pew age and channel data; E3 size]
ROLE_SHIFT: dict[str, dict[str, float]] = {
    "school_student": {"minimal_offchannel": 2.5, "offchannel_responder": 2.0, "heavy_hub": 0.2, "steady": 0.5,
                       "delegator": 0.3, "batch_processor": 0.5},
    "student": {"minimal_offchannel": 1.6, "offchannel_responder": 1.6, "heavy_hub": 0.5},
    "retiree": {"minimal_offchannel": 1.4, "offchannel_responder": 1.3, "heavy_hub": 0.5, "always_on": 0.5,
                "delegator": 0.6},
    "homemaker": {"minimal_offchannel": 1.2, "offchannel_responder": 1.3, "heavy_hub": 0.6},
    "unemployed": {"minimal_offchannel": 1.2},
}


def _wlogmean(key: str, f) -> float:
    tot = sum(v["prevalence"] for v in STYLES.values())
    return sum(v["prevalence"] * f(v["centre"]) for v in STYLES.values()) / tot


def _norm() -> dict[str, float]:
    n = {}
    for d in DIMS:
        if d in PROB_DIMS:
            continue
        if d in ADD_DIMS:
            n[d] = _wlogmean(d, lambda c, d=d: c[d])
        elif d in ("volume", "reply"):
            n[d] = math.exp(_wlogmean(d, lambda c, d=d: math.log(c[d] * (1.0 - c["offchannel"]))))
        else:
            n[d] = math.exp(_wlogmean(d, lambda c, d=d: math.log(c[d])))
    return n


NORM = _norm()


def prevalence(role_family: str | None) -> dict[str, float]:
    sh = ROLE_SHIFT.get(role_family or "", {})
    p = {k: v["prevalence"] * sh.get(k, 1.0) for k, v in STYLES.items()}
    z = sum(p.values())
    return {k: v / z for k, v in p.items()}


def _z(key: str) -> float:
    h = hashlib.sha256(key.encode()).digest()
    return float(np.random.default_rng(int.from_bytes(h[:8], "little")).standard_normal())


def _u(key: str) -> float:
    h = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(h[:8], "little") / 2 ** 64


def pick(key: str, role_family: str | None) -> str:
    p = prevalence(role_family)
    u, acc = _u(key), 0.0
    for k in sorted(p):
        acc += p[k]
        if u < acc:
            return k
    return sorted(p)[-1]


def draw(style: str, key: str) -> dict[str, float]:
    """One person's tendencies around the style centre, normalized (NORM)."""
    c = STYLES[style]["centre"]
    out = {}
    for d in DIMS:
        z = _z(f"{key}:{d}")
        if d in PROB_DIMS:
            p = min(max(c[d], 1e-4), 1 - 1e-4)
            out[d] = round(1.0 / (1.0 + math.exp(-(math.log(p / (1 - p)) + SPREAD_P_DIM.get(d, SPREAD_P) * z))), 5)
        elif d in ADD_DIMS:
            out[d] = round(c[d] - NORM[d] + SPREAD_ADD * z, 5)
        else:
            sd = SPREAD_DIM.get(d, SPREAD)
            out[d] = round(c[d] / NORM[d] * math.exp(sd * z - 0.5 * sd * sd), 5)
    return out


# styles off: no personal shift. bulk_open has no fitted baseline to fall back on, so its neutral is the base.
NEUTRAL = {d: (0.0 if d in PROB_DIMS | ADD_DIMS else 1.0) for d in DIMS}
NEUTRAL["bulk_open"] = BASE["bulk_open"]
