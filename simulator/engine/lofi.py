"""Low-fidelity agents: defined in full, instantiated only when mail reaches them.

Every person in a scenario is an agent with a
complete `AgentProfile` (role, organization, relationships, concerns,
archetype) and its own H_i/B_i/C_i. Tracked agents and other key actors run
the full life loop (simulator/engine/life.py). Most outside agents are low
fidelity: no life loop, no check-ins, no priority queue. They are reactive:

  wake-up     mail delivered to the agent schedules one wake-up at
              delivery + a sampled read delay (the calibrated reply-latency
              distribution); a message may also never be read (`p_read`,
              lower for list mail);
  read        at the wake-up the agent reads the message through the same
              `Simulation.read_message` as everyone (reader slot, testimony,
              misreadings, commitments): acquisition only by reading;
  decide      a cheap calibrated logistic P(reply) on header features
              (`LofiDecision`) plus the agent's own responsiveness offset;
              most messages get no reply, and an unanswered question or
              request is resolved `unanswered`;
  reply       answer (claims selected from its own B_i), deliver (an
              originated deliverable), accept / decline, acknowledge or
              social, submitted through `Simulation.submit`: the same
              Auth_Lambda gate, surface audit and answer key as a full agent;
  initiate    a sparse calendar drawn at start: Poisson times at the agent's
              `initiation_per_month` under a 7x24 shape (thinning), plus
              authored `schedule` rules (a vendor's monthly invoice, a weekly
              newsletter). Each send picks recipients from the agent's own
              relationships.

The writer and reader are per-agent slots like everyone's; the scenario
loader gives low-fidelity agents the cheap path (template writer, identity
reader) unless told otherwise. `Simulation.promote` turns a low-fidelity
agent into a full one (an `AgentRuntime` on the same profile and ledgers)
when an event makes it central.

Reply rate. The reply rate is a distribution over agents, not one number.
Each agent draws a responsiveness offset u_i ~ Normal(0, reply_rate_spread)
on the logit scale once, from its own seeded stream, so its baseline reply
probability is sigmoid(logit(reply_rate) + u_i): a bell curve on the logit
scale whose center (median) is `reply_rate`. Every message is then a
Bernoulli draw at the logistic P(reply) shifted by the same amount, so header
features (To vs Cc, a question, recipient count) still move it. `reply_rate`
defaults to the fitted Enron rate (0.06 for enron_v1_lofi); set it per
scenario (`defaults.lofi.reply_rate`), per agent (`reactive.reply_rate`) or
on the command line (`--lofi-reply-rate`). `reply_rate_spread` 0 gives every
agent the same rate.

All randomness comes from the agent's own seeded stream; nothing here reads
whether an agent is tracked.
"""

from __future__ import annotations

import bisect
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from datetime import timedelta

from simulator.engine.acts import SemanticAct

QUANTILE_LEVELS = [round(x / 40, 3) for x in range(41)]

# Author priors for the uncalibrated arm. Calibrated values come from
# calibration/profiles/enron_v1_lofi.json (calibration/fit_lofi.py).
LOFI_PRIORS: dict = {
    "reply": {"intercept": -1.2, "weights": {"is_to": 0.8, "q": 1.0, "log_n_rec": -0.3}},
    # read delay / reply latency in hours at QUANTILE_LEVELS: hand-set, median about 0.6 h, max 55 h
    "latency_h_quantiles": [round(0.05 * math.exp(7.0 * (q ** 1.4)), 4) for q in QUANTILE_LEVELS],
    "p_read": 1.0,
    "p_read_list": 0.5,
    "reply_all": 0.2,
    # center (median over agents) of the baseline reply probability; None: the reply model's own rate
    "reply_rate": None,
    # sd of the per-agent responsiveness offset on the logit scale (author prior; 0: one shared rate)
    "reply_rate_spread": 0.5,
    "initiation_per_month": 1.0,
    "n_to_dist": [1.0],
    "cc_share": 0.1,
    "n_cc_dist": [1.0],
    "weekly_shape": None,  # None: Mon-Fri 08:00-18:00, else a 7x24 shape (mean 1)
    "intent_mix": {"inform": 0.45, "request": 0.2, "question": 0.15, "social": 0.2},
    # Thread mechanics (calibration/profiles/<profile>_threads.json; 0 here keeps the legacy engine):
    # continue_p  P(a closing reply I receive, an answer, acknowledgement, accept or decline, gets a
    #             follow-up question from me in the same thread)
    # forward_rate  P(I forward a message whose facts I understood to contacts who lack them)
    "continue_p": 0.0,
    "forward_rate": 0.0,
    "fatigue": 0.85,  # continuation falls by this factor per message already in the reply chain
    # this agent's own multipliers (organization archetype draws, simulator/scenario/org_archetypes.py)
    "continue_mult": 1.0,
    "forward_mult": 1.0,
    "reply_odds": 1.0,
    "reply_mult": 1.0,
    "latency_mult": 1.0,
}
CLOSING_ACTS = frozenset({"answer", "acknowledge", "accept", "decline"})
P_MAX = 0.95


def thread_depth(sim, act, cap: int = 60) -> int:
    """Messages above `act` in its reply chain."""
    d, a = 0, act
    while a.in_reply_to is not None and d < cap:
        a = sim.acts.get(a.in_reply_to)
        if a is None:
            break
        d += 1
    return d


def p_continue(sim, act, continue_p: float, fatigue: float) -> float:
    """P(a follow-up question to this closing reply): continue_p, lowered by `fatigue` per message already in
    the chain, so conversations wind down."""
    return min(continue_p * fatigue ** thread_depth(sim, act), P_MAX)
UPDATE_LINES = ["the {t} numbers for this week", "a quick {t} update", "the {t} paperwork you asked about",
                "the revised {t} schedule", "our {t} summary", "the {t} confirmation"]
SOCIAL_LINES = ["is back from vacation next week", "is moving to a new apartment this month",
                "has tickets for the game on Saturday", "is visiting family over the weekend"]


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


class LofiDecision:
    """Calibrated logistic P(reply) on header-level features of a read message:
    is_to, q (the message asks something), log(1 + recipients), internal
    (same organization as the sender), status (reply / forward)."""

    name = "lofi_logistic"

    def __init__(self, reply: dict) -> None:
        self.intercept = float(reply.get("intercept", 0.0))
        self.weights = {k: float(v) for k, v in (reply.get("weights") or {}).items()}

    def p_reply(self, f: dict[str, float], offset: float = 0.0) -> float:
        return _sigmoid(self.intercept + offset + sum(self.weights.get(k, 0.0) * v for k, v in f.items()))

    def base_rate(self, reply: dict) -> float:
        """The model's average reply rate: the fitted `rate` when the profile records it, else sigmoid(intercept)."""
        r = reply.get("rate")
        return float(r) if r else _sigmoid(self.intercept)


def responsiveness_offset(params: "LofiParams", decision: LofiDecision, rng: random.Random) -> tuple[float, float]:
    """Logit-scale offset for one agent and its resulting baseline reply rate:
    shift the model's base rate to the configured center, then add the agent's
    Normal(0, spread) draw."""
    base = decision.base_rate(params.reply)
    shift = _logit(float(params.reply_rate)) - _logit(base) if params.reply_rate is not None else 0.0
    spread = float(params.reply_rate_spread or 0.0)
    u = rng.gauss(0.0, spread) if spread > 0 else 0.0
    off = shift + u
    return off, _sigmoid(_logit(base) + off)


@dataclass
class LofiParams:
    reply: dict
    latency_h_quantiles: list[float]
    p_read: float = 1.0
    p_read_list: float = 0.5
    reply_all: float = 0.2
    reply_rate: float | None = None
    reply_rate_spread: float = 0.5
    initiation_per_month: float = 1.0
    n_to_dist: list[float] = field(default_factory=lambda: [1.0])
    cc_share: float = 0.1
    n_cc_dist: list[float] = field(default_factory=lambda: [1.0])
    weekly_shape: list[list[float]] | None = None
    intent_mix: dict[str, float] = field(default_factory=lambda: dict(LOFI_PRIORS["intent_mix"]))
    schedule: list[dict] = field(default_factory=list)
    continue_p: float = 0.0
    forward_rate: float = 0.0
    fatigue: float = 0.85
    continue_mult: float = 1.0
    forward_mult: float = 1.0
    reply_odds: float = 1.0
    reply_mult: float = 1.0
    latency_mult: float = 1.0

    @classmethod
    def from_layers(cls, *layers: dict | None) -> "LofiParams":
        """Author priors, then each layer in order (later layers win)."""
        d: dict = {}
        for layer in (LOFI_PRIORS, *layers):
            for k, v in (layer or {}).items():
                if v is not None or k == "weekly_shape":
                    d[k] = v
        keys = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in keys})


from simulator.institutions import duties as _DU  # noqa: E402
from simulator.society import engagement as _EN  # noqa: E402

class ReactiveAgent:
    """A low-fidelity agent's whole behavior (no SimPy process of its own)."""

    fidelity = "low"

    def __init__(self, sim, profile, params: LofiParams, decision: LofiDecision | None = None) -> None:
        self.sim, self.p, self.params = sim, profile, params
        self.id = profile.agent_id
        self.decision = decision or LofiDecision(params.reply)
        self.rng = random.Random(f"{sim.run_seed}:lofi:{self.id}")
        # a separate stream, so the responsiveness draw leaves every other draw of the agent unchanged
        self.reply_offset, self.reply_rate = responsiveness_offset(
            params, self.decision, random.Random(f"{sim.run_seed}:lofi-reply:{self.id}"))
        self.promoted_at: float | None = None
        self.sent_to: Counter = Counter()
        self.told: dict[str, set[str]] = {}
        self.counters: Counter = Counter()  # wakeups, reads, replies, never_read, initiations, scheduled, sent
        self._planned = False

    # ------------------------------------------------------------ wake-up
    def _on_duty(self, again, what: str) -> bool:
        """v11: on a duty, the step waits until it ends (simulator/institutions/duties.py)."""
        if not self.sim.__dict__.get("duties"):
            return False
        end = _DU.busy_until(self.sim, self.id, self.sim.env.now)
        if end is None:
            return False
        self.sim.at(_DU.resume_at(self.sim, self.id, end, what), again)
        return True

    def on_mail(self, msg, via: str | None = None) -> None:
        if self.promoted_at is not None:
            return
        p_read = self.params.p_read_list if via else self.params.p_read
        if self.rng.random() >= p_read:
            self.counters["never_read"] += 1
            return
        if "inbox_triage" in getattr(self.sim, "behavior", ()):
            from simulator.society import inbox as IB
            if not IB.glance(self.sim, self.id, msg):  # seen in the list view, not opened
                self.counters["unopened"] += 1
                self.sim.mailboxes[self.id].entry(msg.message_id).dismissed = True
                return
        delay = self.sample_latency_h() * 60.0
        mid = msg.message_id
        self.sim.at(self.sim.env.now + delay, lambda: self.wake(mid))

    def visit_other(self) -> None:
        """The person looks into the Other folder (simulator/society/inbox.py) and reads what they open there."""
        if self.promoted_at is not None:
            return
        from simulator.society import inbox as IB
        for e in IB.inspect_other(self.sim, self.id):
            self.counters["other_opened"] += 1
            self.wake(e.message_id)

    def sample_latency_h(self) -> float:
        qs = self.params.latency_h_quantiles
        lv = QUANTILE_LEVELS if len(qs) == len(QUANTILE_LEVELS) else [i / (len(qs) - 1) for i in range(len(qs))]
        u = self.rng.random()
        i = min(max(bisect.bisect_right(lv, u) - 1, 0), len(qs) - 2)
        a, b = qs[i], qs[i + 1]
        w = (u - lv[i]) / max(lv[i + 1] - lv[i], 1e-12)
        m = float(self.params.latency_mult or 1.0)
        if a > 0 and b > 0:  # log-linear between quantiles
            return m * math.exp(math.log(a) + w * (math.log(b) - math.log(a)))
        return m * (a + w * (b - a))

    def features(self, act, role: str) -> dict[str, float]:
        sp = self.sim.profiles.get(act.sender)
        internal = bool(self.p.org) and sp is not None and sp.org == self.p.org
        rec = act.receptions.get(self.id)
        perceived = (rec.perceived_act if rec is not None else None) or act.speech_act
        return {"is_to": float(role == "to"), "q": float(perceived in ("question", "request", "propose")),
                "log_n_rec": math.log1p(len(act.to) + len(act.cc)), "internal": float(internal),
                "status_reply": float(act.in_reply_to is not None and act.forward_of is None),
                "status_forward": float(act.forward_of is not None)}

    def on_direct(self, act, role: str) -> None:
        """An off-channel message reached me (already heard: channels.DirectChannel): react after a short delay."""
        if self.promoted_at is not None or role == "list":
            return
        from simulator.society.conduct import DIRECT_LATENCY
        delay = self.sample_latency_h() * 60.0 * DIRECT_LATENCY
        self.sim.at(self.sim.env.now + delay, lambda: self.wake_direct(act.act_id))

    def wake_direct(self, act_id: str) -> None:
        if self.promoted_at is not None or self._on_duty(lambda: self.wake_direct(act_id), "direct"):
            return
        sim, t = self.sim, self.sim.env.now
        act = sim.acts.get(act_id)
        rec = act.receptions.get(self.id) if act is not None else None
        if rec is None:
            return
        self.counters["direct_reads"] += 1
        new = [c for c in sim.commitments.C(self.id, t) if c.data.get("message_id") == act_id]
        self._react(act, rec.role, rec.perceived_act or act.speech_act, tuple(rec.understood), new, t)

    def wake(self, message_id: str) -> None:
        if self.promoted_at is not None:
            return  # the life loop reads it now
        if self._on_duty(lambda: self.wake(message_id), "read"):
            return
        sim, t = self.sim, self.sim.env.now
        self.counters["wakeups"] += 1
        if "inbox_triage" in getattr(sim, "behavior", ()):
            from simulator.society import inbox as IB
            if not IB.open_message(sim, self.id, message_id):
                self.counters["skimmed"] += 1
                return
        res = sim.read_message(self.id, message_id)
        if res is None:
            return
        self.counters["reads"] += 1
        act = sim.acts[sim.messages[message_id].act_id]
        rec = act.receptions.get(self.id)
        role = rec.role if rec is not None else "to"
        new = [c for c in sim.commitments.C(self.id, t) if c.data.get("message_id") == message_id]
        perceived = res.perceived_act or act.speech_act
        self._react(act, role, perceived, tuple(res.understood), new, t)

    def _react(self, act, role: str, perceived: str, understood: tuple, new: list, t: float) -> None:
        sim = self.sim
        eng = _EN.on(sim)  # v11 thread engagement: list mail is answered and passed on like any mail
        if eng or role != "list":
            self.maybe_forward(act, understood, t)
        cp = self.params.continue_p * self.params.continue_mult
        if ((eng or role != "list") and not new and act.in_reply_to is not None and perceived in CLOSING_ACTS
                and self.rng.random() < (_EN.p_continue(sim, act, self.id, cp) if eng else
                                         p_continue(sim, act, cp, self.params.fatigue))):
            # the thread goes on: a closing reply to me draws a follow-up question back
            self.counters["continuations"] += 1
            self.send([act.sender], "question", cc=self._reply_cc(act), topics=act.topics, category=act.category,
                      in_reply_to=act.act_id, intent="continue")
            return
        # reply odds act on starting a conversation (answering new mail); inside a thread people answer as fitted
        odds = math.log(max(float(self.params.reply_odds or 1.0), 1e-6)) if act.in_reply_to is None else 0.0
        odds += math.log(max(float(self.params.reply_mult or 1.0), 1e-6))  # organization archetype draw
        if eng:  # a list mail reaches its whole audience (engagement.reply_odds_shift)
            p = self.decision.p_reply(self.features(act, role), self.reply_offset + odds
                                      + _EN.reply_odds_shift(sim, act))
        else:
            p = self.decision.p_reply(self.features(act, role), self.reply_offset + odds) if role != "list" else 0.0
        if "inbox_triage" in getattr(sim, "behavior", ()) and act.channel == "email":
            from simulator.society import inbox as IB
            p *= 1.0 - IB.bulk_of(sim, self.id, act.message_id)
        if "work_processes" in getattr(sim, "behavior", ()):
            from simulator.institutions import work as _W
            if _W.assigned(act, self.id):
                p = 1.0  # v14 assigned work: the handler's job, not discretionary mail
        if self.rng.random() >= p:
            for c in new:
                sim.complete_commitment(c, f"unanswered.{self.id}",
                                        outcome="decline" if c.kind == "rsvp" else "unanswered")
            return
        self.counters["replies"] += 1
        self.reply(act, perceived, new, t)

    def _reply_cc(self, act) -> list[str]:
        sim = self.sim
        eng = _EN.on(sim)
        if self.rng.random() >= (_EN.p_reply_all(sim, act, self.id, self.params.reply_all) if eng
                                 else self.params.reply_all):
            return []
        return [r for r in (*act.to, *act.cc) if r not in (self.id, act.sender) and r in sim.mailboxes
                and (eng or r not in sim.lists)]  # v11: answering all of a list mail reaches the list

    def maybe_forward(self, act, understood: tuple[str, ...], t: float) -> None:
        """Forward what I understood to one or two contacts who lack it, at my forward rate."""
        sim = self.sim
        claims = tuple(c for c in understood if (cl := sim.world.claims.get(c)) is not None
                       and (cl.protected is None or cl.origin_agent == self.id))
        if not claims or self.rng.random() >= min(self.params.forward_rate * self.params.forward_mult, P_MAX):
            return
        seen = {act.sender, *act.to, *act.cc}
        pool = [(a, w) for a, w in self.contacts()
                if a not in seen and a not in sim.lists and not all(a in self.told.get(c, set()) for c in claims)]
        to = self._sample(pool, self._k(self.params.n_to_dist))
        if to:
            self.counters["forwards"] += 1
            self.send(to, "inform", claims=claims, topics=act.topics, category=act.category, forward_of=act.act_id,
                      intent="forward")

    # ------------------------------------------------------------ replies
    def reply(self, act, perceived: str, new, t: float) -> None:
        sim = self.sim
        if perceived in ("question", "request") and "handoff" in getattr(sim, "behavior", ()):
            from simulator.society import conduct as SC
            target = SC.handoff(sim, self.id, act)
            if target is not None:  # passed to someone the role allows (staff, colleague, family)
                self.counters["handoffs"] += 1
                self.send([target], perceived, topics=act.topics, category=act.category, forward_of=act.act_id,
                          task=dict(act.task) if act.task else None, intent="handoff",
                          channel="direct" if act.channel == "direct" else "email")
                for c in new:
                    if c.resolved_at is None:
                        sim.complete_commitment(c, f"handoff.{self.id}", outcome="handed_off")
                return
        cc = self._reply_cc(act)
        kw = dict(topics=act.topics, category=act.category, in_reply_to=act.act_id, intent="reply", cc=cc,
                  channel="direct" if act.channel == "direct" else "email")
        if perceived == "question":
            self.send([act.sender], "answer", claims=self.select_claims(act.topics, t, exclude_source=act.sender),
                      **kw)
        elif perceived == "request":
            noun = (act.task or {}).get("noun") or "what you asked for"
            cid = sim.originate(self.id, f"{noun[:1].upper() + noun[1:]} from {self.p.name} is attached",
                                kind="deliverable", topics=act.topics)
            self.send([act.sender], "answer", claims=(cid,), **kw)
        elif perceived == "propose":
            self.send([act.sender], "accept" if self.rng.random() < 0.6 else "decline", **kw)
        elif act.category in ("social", "personal"):
            self.send([act.sender], "social", **kw)
        else:
            self.send([act.sender], "acknowledge", **kw)
        for c in new:
            if c.resolved_at is None:
                sim.complete_commitment(c, f"handled.{self.id}")

    def select_claims(self, topics, t: float, *, exclude_source: str | None = None, k: int = 2) -> tuple[str, ...]:
        """Claims this agent believes (its own B_i) on the topics, freshest first."""
        sim, ts, cands = self.sim, set(topics), []
        for cid in sim.beliefs.B(self.id, t):
            c = sim.world.claims.get(cid)
            if c is None or (ts and not ts & set(c.topics)) or c.kind == "meeting":
                continue
            if c.protected is not None and c.origin_agent != self.id:
                continue
            rec = sim.ledger.provenance(self.id, cid)
            if rec is None or (exclude_source and rec.source_agent == exclude_source):
                continue
            cands.append((rec.learned_at, cid))
        cands.sort(reverse=True)
        return tuple(cid for _, cid in cands[:k])

    # ------------------------------------------------------------ initiation
    def contacts(self) -> list[tuple[str, float]]:
        return [(o, r.tie()) for o, r in sorted(self.p.relationships.items())
                if o in self.sim.mailboxes and o != self.id and self.sim.in_book(self.id, o)]

    def shape(self, local) -> float:
        ws = self.params.weekly_shape
        if ws is None:
            return 1.0 if local.weekday() < 5 and 8 <= local.hour < 18 else 0.0
        return float(ws[local.weekday()][local.hour])

    def plan(self, start: float, end: float) -> None:
        """Draw the sparse initiation calendar for [start, end): a Poisson
        process at `initiation_per_month` modulated by the 7x24 shape (exact
        thinning), plus the authored schedule rules."""
        if self._planned:
            return
        self._planned = True
        sim, cal = self.sim, self.sim.calendar
        rate = self.params.initiation_per_month / (30 * 1440.0)  # per minute, at shape 1
        ws = self.params.weekly_shape
        smax = max(max(r) for r in ws) if ws else 1.0
        if ws is None:
            rate *= 168.0 / 50.0  # the 50 working hours carry the weekly mass
        if rate > 0 and self.contacts():
            t = start
            while True:
                t += self.rng.expovariate(rate * smax)
                if t >= end:
                    break
                if self.rng.random() * smax < self.shape(cal.local(t, self.p.schedule.tz)):
                    sim.at(t, self.initiate)
        for rule in self.params.schedule:
            for k, t in enumerate(self._rule_times(rule, start, end)):
                sim.at(t, lambda rule=rule, k=k: self.scheduled(rule, k + 1))

    def _rule_times(self, rule: dict, start: float, end: float) -> list[float]:
        cal, tz = self.sim.calendar, self.p.schedule.tz
        out, day = [], cal.local(start, tz).replace(hour=0, minute=0, second=0, microsecond=0)
        h = float(rule.get("hour", 9))
        every = rule.get("every", "weekly")
        while cal.minutes(day) < end:
            hit = (every == "monthly" and day.day == int(rule.get("day", 1))) or \
                  (every == "weekly" and day.weekday() in tuple(rule.get("weekdays", (0,))))
            if hit:
                t = cal.minutes(day.replace(hour=int(h), minute=int(round(h % 1 * 60))))
                if start <= t < end:
                    out.append(t)
            day += timedelta(days=1)
        return out

    def scheduled(self, rule: dict, n: int) -> None:
        if self.promoted_at is not None or self._on_duty(lambda: self.scheduled(rule, n), "scheduled"):
            return
        sim = self.sim
        to = [a for a in rule.get("to", []) if a in sim.mailboxes]
        if not to:
            return
        when = sim.calendar.local(sim.env.now, self.p.schedule.tz).strftime("%b %d")
        topics = tuple(rule.get("topics", ()))
        cid = sim.originate(self.id, rule.get("content", "Notice no. {n} ({date})").format(n=n, date=when),
                            kind="notice", topics=topics, category=rule.get("category", "routine"))
        self.counters["scheduled"] += 1
        self.send(to, rule.get("speech_act", "inform"), claims=(cid,), topics=topics,
                  category=rule.get("category", "routine"), intent="scheduled")

    def _k(self, dist: list[float]) -> int:
        return self.rng.choices(range(1, len(dist) + 1), dist)[0] if dist else 1

    def initiate(self) -> None:
        if self.promoted_at is not None or self._on_duty(self.initiate, "initiate"):
            return
        sim, t = self.sim, self.sim.env.now
        cs = self.contacts()
        if not cs:
            return
        self.counters["initiations"] += 1
        names, w = zip(*cs)
        first = self.rng.choices(names, [max(x, 1e-3) for x in w])[0]
        pool = [(a, x) for a, x in cs if a != first]
        to = [first] + self._sample(pool, self._k(self.params.n_to_dist) - 1)
        rest = [(a, x) for a, x in pool if a not in to]
        cc = self._sample(rest, self._k(self.params.n_cc_dist)) if self.rng.random() < self.params.cc_share else []
        rel = self.p.relationships.get(first)
        personal = rel is not None and rel.type in ("family", "friend")
        mix = {"social": 1.0} if personal else self.params.intent_mix
        kind = self.rng.choices(list(mix), list(mix.values()))[0]
        topic = self._topic()
        topics = (topic,) if topic else ()
        label = (topic or "account").replace("_", " ")
        if kind == "social":
            claims = ()
            if self.rng.random() < 0.3:
                claims = (sim.originate(self.id, f"{self.p.name.split()[0]} {self.rng.choice(SOCIAL_LINES)}",
                                        kind="personal", topics=topics, category="personal"),)
            self.send(to, "social", cc=cc, claims=claims, topics=topics, category="social", intent="lofi_social")
        elif kind == "request":
            due = t + self.rng.choice([1, 2, 3]) * 1440.0
            self.send(to, "request", cc=cc, topics=topics, intent="lofi_request",
                      task={"noun": self.rng.choice(UPDATE_LINES).format(t=label), "due": due, "effort": 1})
        elif kind == "question":
            self.send(to, "question", cc=cc, topics=topics, intent="lofi_question")
        else:
            known = tuple(c for c in self.select_claims(topics, t, k=1)
                          if not all(a in self.told.get(c, set()) for a in to))
            if known and self.rng.random() < 0.4:
                claims = known
            else:
                claims = (sim.originate(self.id, f"{self.p.name} sent {self.rng.choice(UPDATE_LINES).format(t=label)}",
                                        kind="notice", topics=topics),)
            self.send(to, "inform", cc=cc, claims=claims, topics=topics, intent="lofi_inform")

    def _sample(self, pool: list[tuple[str, float]], k: int) -> list[str]:
        out, pool = [], list(pool)
        while pool and len(out) < k:
            a = self.rng.choices([x for x, _ in pool], [max(w, 1e-3) for _, w in pool])[0]
            out.append(a)
            pool = [x for x in pool if x[0] != a]
        return out

    def _topic(self) -> str | None:
        if not self.p.concerns:
            return None
        ts, w = zip(*sorted(self.p.concerns.items()))
        return self.rng.choices(ts, w)[0]

    # ------------------------------------------------------------ sending
    def send(self, to, speech_act: str, *, cc=(), claims=(), refs=(), topics=(), category: str = "routine",
             in_reply_to: str | None = None, forward_of: str | None = None, task: dict | None = None,
             intent: str = "lofi", channel: str = "email", decided_at: float | None = None):
        to = tuple(dict.fromkeys(a for a in to if a != self.id))
        if not to or not self.sim.is_active(self.id):
            return None
        cc = tuple(a for a in dict.fromkeys(cc) if a != self.id and a not in to)
        if "offchannel" in getattr(self.sim, "behavior", ()):
            from simulator.society import conduct as SC
            if channel == "email":
                channel = SC.route(self.sim, self.id, (*to, *cc), intent, claims=claims, forward_of=forward_of)
            else:  # carried over from the parent (v11: only if it can carry the act)
                channel = SC.fit(self.sim, self.id, channel, (*to, *cc), intent, claims, forward_of)
        act = SemanticAct(act_id=self.sim.nid("act", self.id), sender=self.id, to=to, cc=cc, channel=channel,
                          speech_act=speech_act, claims=tuple(claims), refs=tuple(refs), topics=tuple(topics),
                          category=category, in_reply_to=in_reply_to, forward_of=forward_of, task=task,
                          intent=intent, decided_at=decided_at)
        out = self.sim.submit(act)
        if out is not None:
            self.counters["sent"] += 1
            for r in act.recipients:
                self.sent_to[r] += 1
                for c in act.claims:
                    self.told.setdefault(c, set()).add(r)
        else:
            self.counters["rejected_or_dropped"] += 1
        return out
