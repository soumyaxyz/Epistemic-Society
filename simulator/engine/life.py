"""The agent life loop: each agent lives on its own timeline (a SimPy process).

Behavior model:

    loop:
        wait until next check-in      # weekly 7x24 intensity (+ optional Hawkes
                                      # self-excitation); or an interrupt
        delivered mail -> queue       # mail is only seen at a check-in
        refresh priorities            # importance * relevance + urgency, decayed
        act on items whose priority clears the current mode's threshold,
            highest first, up to the attention budget (probabilistic, seeded):
            read + reply / forward / ignore, advance a commitment, run an intent
        every outgoing act: Auth_Lambda -> (email) render -> audit -> send

One queue per agent holds unread mail, the agent's own commitments C_i(t) and
self-initiated intents. Urgency comes only from deadlines the agent knows
(its own C_i, with deadline changes read off its own H_i): an unread deadline
change creates no urgency, so the agent misses the real deadline and the
answer key records why. High-impact events (severity x closeness) create
intents and interrupt any mode whose (finite) interrupt threshold they clear.

Nothing here reads whether an agent is tracked, the world state, or another
agent's ledgers; all randomness comes from the agent's own seeded stream.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field

import simpy

from simulator.agents.profile import OFF_HOURS_INTENT_MIX, AgentProfile
from simulator.engine.acts import OBLIGATING_ACTS, SemanticAct
from simulator.engine.calendar import BASE_RATES, WeeklyBaseline
from simulator.engine.lofi import CLOSING_ACTS, p_continue
from simulator.engine.priority import (
    PRIORS, clip, deadline_pressure, decay, impact, p_act, priority, relevance,
)
from simulator.slots.decision import DecisionModel, DecisionState, RuleDecision

INTENT_IMPORTANCE = {"routine_request": 0.45, "fyi": 0.4, "question": 0.4, "social": 0.35, "status_update": 0.5,
                     "schedule_meeting": 0.45, "chat_ping": 0.35}
DEFAULT_NOUNS = ["the latest {t} numbers", "a {t} summary", "the {t} schedule", "your notes on {t}",
                 "the {t} draft", "an update on {t}", "the {t} figures for this week"]
CC_INTENTS = {"routine_request", "fyi", "status_update", "coordinate", "question", "inform", "deliver"}
# new-mail intents whose handler fixes the recipients; a calibrated To distribution tops them up
TOPUP_INTENTS = {"social", "status_update", "task_done", "inform", "coordinate"}
# v14 work_processes: generic work intents that migrate into the processes that cause them (process spec §6)
MIGRATED_INTENTS = ("routine_request", "status_update", "schedule_meeting")


# Engine behavior switches (generation.behavior). Each fixes a defect found in the 2026-11-12 audit
# and can be switched off alone for ablation.
#   intent_integrate  new intents accrue over the whole time since the last check-in, weighted by the person's
#                     activity level (working mix) and its complement (off-hours mix), instead of only the
#                     last 180 minutes at the check-in's own mode
#   reply_cc          every reply path (answer, deliver, accept, RSVP, follow-up) keeps the parent's other
#                     recipients with the calibrated reply-all probability; work Cc candidates include every
#                     work tie (collaborators, institutions, academic ties), not only manager/colleague/report
#   activity_reshape  (calibration time) the organization's rhythm settings reshape the activity shape that
#                     decides acting, not only the check-in clock
#   vary_people       (generate.py) the run seed seeds the per-person and per-organization draws
#   recipient_sampling  new mail goes to ties drawn from the whole relevance-weighted network,
#                     P(tie) proportional to relevance ** traits.recipient_beta (fitted), instead of only the
#                     decision's top 3k (which sends every new email to the same few people)
BEHAVIOR_V5 = ("intent_integrate", "reply_cc", "activity_reshape", "vary_people")
#   sessions          work comes in sessions: a check-in that acts excites further check-ins (Hawkes
#                     self-excitation on the check-in rate; the cascading-Poisson account of email bursts),
#                     branching ratio traits.session_alpha, decay traits.session_beta_min (both fitted)
#   lofi_archetype    (calibration time and loader) the organization's archetype also shapes its low-fidelity
#                     people: weekly rhythm (start_h, off-hours, weekend), Cc share and To/Cc counts, around the
#                     shared low-fidelity profile; a person's own `reactive` settings win over that shared
#                     profile (before, every low-fidelity person in every world had the one Enron rhythm)
BEHAVIOR_V6 = BEHAVIOR_V5 + ("recipient_sampling",)
BEHAVIOR_V7 = BEHAVIOR_V6 + ("sessions",)
BEHAVIOR_V8 = BEHAVIOR_V6 + ("lofi_archetype",)
BEHAVIOR_V9 = BEHAVIOR_V8 + ("archetype_threads",)  # archetype settings reach forward_propensity, fatigue, recipient_beta
# v10: the society layer (simulator/society): every actor a role x style; off-channel, handoff, event mail and
# graymail at both fidelities
BEHAVIOR_V10 = BEHAVIOR_V9 + ("society_roles", "society_styles", "offchannel", "handoff", "event_mail",
                              "graymail", "inbox_triage", "priority_inbox")
# Diagnostic switches only (exp11), retired from every engine version: they forced acts onto email because the
# medium they would really use (record system, chat, shared drive, meeting) is not modeled. The email corpus is
# an observation; which activities appear in it belongs to the institution's processes.
#   channel_fit   a channel must be able to carry the act (a forwarded original or a work product needs a
#                 written channel, more than a few recipients a group channel); excluded before preference
#   channel_pref  preference among feasible channels adds the recipient's proximity, the act's urgency and the
#                 institution's channel policy (neutral until evidence) to style and era
BEHAVIOR_DIAGNOSTIC = ("channel_fit", "channel_pref")
# v11 (in progress): institutional processes, staffing and communication capacity
#   processes     institutional processes (simulator/institutions): meeting series so far
#   engagement    thread engagement fitted on D_G-train: continuation and reply-all by depth, audience,
#                 participation and exposure; list mail answered like any mail; storm protection by era
BEHAVIOR_V11 = BEHAVIOR_V10 + ("processes", "engagement")
# v1.0 release: email timing as decide / compose / send (simulator/society/sending.py)
BEHAVIOR_V12 = BEHAVIOR_V11 + ("outbox", "causal_day", "compose_later", "offhours_events", "home_routing",
                               "working_time", "workload", "blockers")
#   compose_later    reading, deciding and composing are separate: a reply decided on reading is written at once or
#                    later (P_DEFER_*); a deferred reply competes with other work at later check-ins and expires
#                    unwritten after drop_after_min (abandoned)
#   offhours_events  outside work, work mail starts only from the person's own evening-work habit (causal_day's
#                    acting level), events, commitments and follow-ups; the spontaneous off-hours stream is social
#   home_routing     social mail to family and friends written away from work goes through a personal account or
#                    phone (the untracked direct channel), not the work account
#   working_time     being awake, having access to mail and being willing to work are three states. A person works
#                    only in a session: their working day, an evening or weekend session their working-time style
#                    draws for the day (society/daylife.py), or, for shift staff, the time around their shifts
#                    (institutions/rota.py). Off duty a look at mail is acquisition: what is read is known, and the
#                    decision to answer waits for the next session; only items above the off-duty threshold (or in
#                    an on-call remit, institutions/oncall.py) are acted on. An evening or weekend session is spent
#                    on the person's own work (commitments, replies already owed, follow-ups); new mail and new
#                    discretionary messages meet the off-duty threshold there. Intentions that arise off duty are
#                    personal (to family and friends).
#   workload         work and life take time (society/workload.py): each person's days hold their archetype's
#                    activities (scheduled, focus, life roles), each with its own duration; requests and tasks
#                    take hours of focus work before the deliverable goes out (a quick acknowledgement at once);
#                    reading and writing take minutes, and a look at mail is a sitting of limited length.
#                    In the last minutes of the working day people wrap up: no new focus work, and what they owe
#                    (deferred replies, answers, follow-ups) is cleared before they leave (Pew 2002: most important
#                    work email is answered by the end of the day).
#   blockers         substantive work waits on real dependencies (society/blockers.py): an answer on topics the
#                    person holds no belief about waits on asking a colleague whose work covers them; a request's
#                    work waits on the input it needs; work in a category the organization reserves for approval
#                    waits on the manager's review. A quick acknowledgement still goes out at once.
# Deferral of composition [E2]: 26% of replies and forwards happen in a later session than the first read
# (Sarrafzadeh et al. 2019, WSDM, enterprise Outlook logs); people defer responding to 37% of messages that need
# a reply (Dabbish & Kraut 2006, cited there). Reading itself is quick: 70% of new mail was attended to within six
# seconds of arrival in an early-2000s office (Jackson, Dawson & Wilson 2003, IJIM).
P_DEFER_NEED_REPLY = 0.37
P_DEFER_REPLY = 0.26
# evaluation after v1.0-rc1: what a mailbox still holds at collection (simulator/society/keeping.py)
# v13 is an evaluation record: its pre-2002 30-day purge is contradicted by the Enron maildir and was added to
# match Enron (Class C); the generic configuration runs v12 (no keeping model) until the delivered/stored
# layers are designed from evidence.
BEHAVIOR_V13 = BEHAVIOR_V12 + ("mailbox_keeping",)
# v14 (2026-12-07 consolidated plan): completes the original architecture on top of v12 (no keeping model)
#   work_processes   institutional work creates reasons to communicate (institutions/work.py): reporting cycles
#                    and deadline calendars, work queues with escalation, document circulation through approval
#                    chains, and organizational responses to outside events taken on by responders who acquired
#                    them; the generic work intents (MIGRATED_INTENTS) leave the spontaneous mix of placed people
#   goals            G_i (society/goals.py): a person's open obligations shape what their own spontaneous
#                    messages are about, alongside their concerns
#   world_conditions recurring world conditions from a sourced timeline file (scenario/timeline.py): weather and
#                    market series in W(t); anomalies become dated public events through the thin GameMaster
#   motivated_deletion  stored = delivered less deletions an actor makes for a scenario-declared motive after
#                    acquiring its trigger (society/storage.py); nothing is deleted by default
#   writer_context   the writer receives who is writing, to whom, about what work, in what situation and in what
#                    personal manner (slots/persona.py); the claim list is unchanged. Rendering only: rule-mode
#                    simulation is unaffected
BEHAVIOR_V14 = BEHAVIOR_V12 + ("work_processes", "goals", "world_conditions", "motivated_deletion", "writer_context")
BEHAVIOR_ALL = tuple(dict.fromkeys(BEHAVIOR_V7 + BEHAVIOR_V13 + BEHAVIOR_V14 + BEHAVIOR_DIAGNOSTIC))
INTEGRATE_STEP_MIN = 30.0
INTEGRATE_MAX_MIN = 7 * 1440.0
PERSONAL_TIES = ("family", "friend")
from simulator.institutions import duties as _DU  # noqa: E402
from simulator.society import engagement as _EN  # noqa: E402
RECIPIENT_FLOOR = 0.05  # recipient_sampling: ties below this relevance for the category are not written to
# working_time: shift staff read and write work mail at the station around a shift (handover, charting); during
# the shift itself they are on duty (duties.py) [E3]
SHIFT_MAIL_BEFORE_MIN = 30.0
SHIFT_MAIL_AFTER_MIN = 30.0
OWN_WORK_ITEMS = ("commitment", "deferred", "followup")  # what an evening or weekend session is spent on
from simulator.institutions import oncall as _OC  # noqa: E402
from simulator.society import workload as _WL  # noqa: E402
from simulator.society import goals as _GO  # noqa: E402
from simulator.society import exposure as _EX  # noqa: E402
from simulator.institutions import work as _W  # noqa: E402
from simulator.society import blockers as _BK  # noqa: E402
ASKING_INTENTS = ("ask_for_info", "ask_for_input", "seek_approval")  # a request made to unblock one's own work


class Activity:
    """A person's smooth activity level in [0, 1] (calibration.sample_activity).

    The level at local time t is the person's own 7x24 send shape, read at t
    minus their personal shift and that day's sampled shift (linear between
    hourly cells, wrapping around the week), times their weekend multiplier
    on Saturday and Sunday, divided by their weekday peak. No window and no
    edge: at each check-in the agent is in working mode with probability
    equal to the level, so acting is priority times activity in expectation."""

    def __init__(self, spec: dict, key: str) -> None:
        shape = [float(x) for x in spec["shape"]]
        peak = max(shape[:120]) or 1.0
        self.lvl = [x / peak for x in shape]
        self.shift = float(spec.get("shift_h", 0.0))
        self.day_sd = float(spec.get("day_sd", 0.0))
        self.wm = float(spec.get("weekend_mult", 1.0))
        self.busy_sigma = float(spec.get("busy_sigma", 0.0))
        self.awake_frac = [float(x) for x in spec["awake"]] if spec.get("awake") else None  # causal_day
        self.weekend_work = spec.get("weekend_work")  # causal_day: per-day weekend work (society/daylife.py)
        self.evening = spec.get("evening")  # causal_day: per-day evening session (working-time style)
        self.off_rate = spec.get("off_rate")  # check-ins per hour off work while awake (checking habit)
        self.key = key
        self.spec = spec
        self._days: dict = {}

    def _day(self, d) -> tuple[float, float]:
        """That day's time shift ~ Normal(0, day_sd) and busyness ~ LogNormal with mean 1."""
        hit = self._days.get(d)
        if hit is None:
            r = random.Random(f"{self.key}:{d.isoformat()}")
            s = r.gauss(0.0, self.day_sd) if self.day_sd > 0 else 0.0
            b = math.exp(r.gauss(-self.busy_sigma ** 2 / 2.0, self.busy_sigma)) if self.busy_sigma > 0 else 1.0
            hit = self._days[d] = (s, b)
        return hit

    def level(self, local) -> float:
        s, busy = self._day(local.date())
        h = local.weekday() * 24 + local.hour + local.minute / 60.0 - self.shift - s - 0.5
        i = math.floor(h)
        f = h - i
        v = (1.0 - f) * self.lvl[i % 168] + f * self.lvl[(i + 1) % 168]
        if local.weekday() >= 5:
            v *= self.wm
        if self.weekend_work and self.weekend_at(local):
            return 1.0
        if self.evening and self.evening_at(local):
            return 1.0
        return min(1.0, max(0.0, v * busy))

    def evening_at(self, local) -> bool:
        """In a workday evening session with work email at this moment: that day's draw says the person works
        that evening (p) with access (p_email), the session starting at a uniform time inside their window."""
        wd = local.weekday()
        if wd >= 5 or not self.evening:
            return False
        r = random.Random(f"{self.key}:evening:{local.date().isoformat()}")
        if not (r.random() < self.evening["p"] and r.random() < self.evening["p_email"]):
            return False
        lo, hi = self.evening["windows"][wd]
        ln = float(self.evening["len"])
        st = lo + r.random() * max(hi - lo - ln, 0.0)
        h = local.hour + local.minute / 60.0
        return st <= h < st + ln

    def session(self, local) -> str | None:
        """The work session at this moment: regular (the working day), extra (an evening or weekend session), or
        None (off work)."""
        if self.weekend_work and self.weekend_at(local):
            return "extra"
        if self.evening and self.evening_at(local):  # an evening of own work, or a physician's inbox evening
            return self.evening.get("kind", "extra")
        return "regular" if self.level(local) >= 0.5 else None

    def weekend_at(self, local) -> bool:
        """Working with work email at this weekend moment: that day's draw says the person works (p) at a place
        with email (p_email), and the moment falls in their block."""
        wd = local.weekday()
        if wd < 5 or not self.weekend_work:
            return False
        lo, hi = self.weekend_work["blocks"][wd - 5]
        h = local.hour + local.minute / 60.0
        if not lo <= h < hi:
            return False
        r = random.Random(f"{self.key}:weekend:{local.date().isoformat()}")
        return r.random() < self.weekend_work["p"] and r.random() < self.weekend_work["p_email"]

    def awake(self, local) -> float:
        """Fraction awake at local time (causal_day), read like the level; 1 when the day has no sleep record."""
        if self.awake_frac is None:
            return 1.0
        s, _ = self._day(local.date())
        h = local.weekday() * 24 + local.hour + local.minute / 60.0 - self.shift - s - 0.5
        i = math.floor(h)
        f = h - i
        return (1.0 - f) * self.awake_frac[i % 168] + f * self.awake_frac[(i + 1) % 168]
PERSONAL_PLANS = ["I'm taking Friday afternoon off", "I'll be out at a dentist appointment Tuesday morning",
                  "we're heading out of town this weekend", "I'm working from home tomorrow",
                  "I'm coaching my kid's soccer game Saturday", "I'm finally repainting the kitchen this weekend"]
STATUS_LINES = ["{t} work is on track for this week", "{t} items are slightly behind; catching up tomorrow",
                "{t} review is done; two follow-ups open", "{t} numbers are in and look in line"]


@dataclass
class Intent:
    kind: str
    created: float
    importance: float
    topics: tuple[str, ...] = ()
    category: str = "routine"
    claims: tuple[str, ...] = ()
    recipients: tuple[str, ...] = ()
    data: dict = field(default_factory=dict)


@dataclass
class Item:
    kind: str  # mail | deferred | commitment | followup | intent
    ref: object
    prio: float
    importance: float = 0.0
    rel: float = 0.0
    urg: float = 0.0


class AgentRuntime:
    def __init__(self, sim, profile: AgentProfile, decision: DecisionModel | None = None, *,
                 hawkes: bool = False, hawkes_alpha: float = 0.5, hawkes_beta_min: float = 45.0) -> None:
        self.sim, self.p = sim, profile
        self.id = profile.agent_id
        self.decision = decision or RuleDecision()
        self.rng = random.Random(f"{sim.run_seed}:life:{self.id}")
        if profile.weekly_rates is not None:  # calibrated 7x24 shape (simulator/scenario/calibration.py)
            self.baseline = WeeklyBaseline([[x * profile.traits.responsiveness for x in row]
                                            for row in profile.weekly_rates])
        else:
            self.baseline = WeeklyBaseline.from_schedule(profile.schedule, profile.traits.responsiveness)
        self.activity = Activity(profile.activity, f"{sim.run_seed}:activity:{self.id}") if profile.activity else None
        self.hawkes, self.h_alpha, self.h_beta = hawkes, hawkes_alpha, hawkes_beta_min
        if "sessions" in getattr(sim, "behavior", ()):
            self.hawkes = True
            self.h_alpha, self.h_beta = profile.traits.session_alpha, profile.traits.session_beta_min
        self.intents: list[Intent] = []
        self.deferred: dict[str, float] = {}
        self._decided: float | None = None  # decision time of the item being handled (SemanticAct.decided_at)
        self._drafts: dict = {}  # message id -> the reply decided on reading, to be written later (compose_later)
        self._held: dict = {}  # working_time: message id -> what was read off duty, the decision still to come
        self._session: str | None = None  # working_time: the session of the current check-in
        self._shifts: list | None = None  # working_time: this person's shifts (rota), when they have any
        self._focus: str | None = None  # workload: the focus activity of the current check-in
        self._busy_until = 0.0  # workload: the end of the current look at mail
        self._spent = 0.0  # workload: minutes spent in the current sitting
        self.checkins: list[tuple[float, str, int]] = []
        self.actions: list[float] = []
        self.recurring: list[dict] = []
        self._recurring_done: set[tuple[str, float]] = set()
        self.proc = None
        self.waiting = False
        self.last_checkin: float | None = None
        self.recent_impact = (0.0, 0.0)
        self.sent_to: Counter = Counter()
        self.received_from: Counter = Counter()
        self.impacts: list[dict] = []
        self.told: dict[str, set[str]] = {}  # claim -> who I already told (my own memory of my sends)
        self._C: list = []

    # ------------------------------------------------------------- timing
    def mode(self, t: float) -> str:
        if self.sim.__dict__.get("duties") and _DU.busy_until(self.sim, self.id, t) is not None:
            return "unavailable"  # v11: on a duty
        return self.p.schedule.mode(self.sim.calendar, t)

    def act_mode(self, t: float) -> str:
        """The mode this agent acts in now. With a sampled activity: working
        with probability equal to the activity level, otherwise off hours;
        unavailable periods (vacation, travel) are scenario facts and stay.
        Without one: the schedule's mode."""
        if self.sim.__dict__.get("duties") and _DU.busy_until(self.sim, self.id, t) is not None:
            return "unavailable"  # v11: on a duty (simulator/institutions/duties.py)
        if self.activity is None or self.p.schedule.unavailable_reason(t) is not None:
            return self.mode(t)
        if "working_time" in getattr(self.sim, "behavior", ()):
            self._session = self.session(t)
            self._focus = _WL.in_focus(self.sim, self.id, t) if (self._session and "workload" in self.sim.behavior) \
                else None
            return "working" if self._session else "off_hours"
        lvl = self.activity.level(self.sim.calendar.local(t, self.p.schedule.tz))
        return "working" if self.rng.random() < lvl else "off_hours"

    def shifts(self) -> list:
        """This person's shifts, (start, end), from the duty registry (rota.py); empty for everyone else."""
        if self._shifts is None:
            reg = self.sim.__dict__.get("duties") or {}
            self._shifts = [(a, b) for a, b, k, _ in reg.get(self.id, ()) if k == "shift"]
        return self._shifts

    def session(self, t: float) -> str | None:
        """working_time: the work session at t. Shift staff work mail around their shifts; everyone else in the
        sessions of their day (Activity.session)."""
        sh = self.shifts()
        if sh:
            for a, b in sh:
                if a - SHIFT_MAIL_BEFORE_MIN <= t < a or b <= t < b + SHIFT_MAIL_AFTER_MIN:
                    return "regular"
            return None
        return self.activity.session(self.sim.calendar.local(t, self.p.schedule.tz))

    def rate(self, t: float) -> float:
        """Check-ins per hour at t: weekly baseline in local time, holidays
        and unavailable periods applied, times a stress boost after a recent
        high-impact event, plus Hawkes self-excitation if enabled."""
        cal = self.sim.calendar
        local = cal.local(t, self.p.schedule.tz)
        r = self.baseline.rate(local)
        if self.p.schedule.unavailable_reason(t) is not None or (
                self.sim.__dict__.get("duties") and _DU.busy_until(self.sim, self.id, t) is not None):
            r = BASE_RATES["unavailable"] * self.p.traits.responsiveness
        elif ("working_time" in getattr(self.sim, "behavior", ()) and self.activity is not None
              and self.activity.weekend_work and self.activity.weekend_work.get("work_rate")
              and (self.shifts() or self.activity.weekend_at(local) or self.activity.evening_at(local))):
            wr = float(self.activity.weekend_work["work_rate"])
            if self.shifts():  # shift staff: work rate around a shift, the checking habit's rate off work
                on = self.session(t) is not None
                r = wr if on else (self.activity.off_rate or r) * max(self.activity.awake(local), 0.05)
            else:
                r = max(r, wr)  # a session drawn for the day (working-time style)
        elif (self.activity is not None and self.activity.weekend_work
              and self.activity.weekend_work.get("work_rate") and self.activity.weekend_at(local)):
            r = max(r, float(self.activity.weekend_work["work_rate"]))  # a worked weekend block (causal_day)
        elif local.date() in cal.holidays and self.p.weekly_rates is not None:
            r = self.baseline.rates[6][local.hour]  # a holiday runs at the Sunday rate
        elif local.date() in cal.holidays and r == BASE_RATES["working"] * self.p.traits.responsiveness:
            r = BASE_RATES["off_hours"] * self.p.traits.responsiveness
        imp, t_imp = self.recent_impact
        if imp > 0:
            r *= 1.0 + 4.0 * imp * decay(t - t_imp, 12 * 60.0)
        if self.hawkes and self.actions:
            r += sum(self.h_alpha * 60.0 / self.h_beta * math.exp(-(t - a) / self.h_beta)
                     for a in self.actions[-20:] if t - a < 8 * self.h_beta)
        return max(r, 1e-4)

    def next_delay(self, t0: float) -> float:
        """Exact sampling from the piecewise-constant (hourly) intensity."""
        e = self.rng.expovariate(1.0)
        t = t0
        for _ in range(24 * 60):
            seg_end = (math.floor(t / 60.0) + 1) * 60.0
            if self.sim.__dict__.get("duties"):  # v11: a duty starts or ends inside the hour
                b = _DU.next_boundary(self.sim, self.id, t)
                if b is not None and b < seg_end:
                    seg_end = b
            r = self.rate(t) / 60.0
            if r * (seg_end - t) >= e:
                return t + e / r - t0
            e -= r * (seg_end - t)
            t = seg_end
        return t - t0

    def start(self) -> None:
        if self.proc is None:
            self.proc = self.sim.env.process(self.loop())

    def loop(self):
        env = self.sim.env
        w = self.sim.active.get(self.id)
        if w is not None and w[0] is not None and env.now < w[0]:
            yield env.timeout(w[0] - env.now)  # not yet in the world (D13)
        while True:
            if w is not None and w[1] is not None and env.now >= w[1]:
                return  # left the world
            self.waiting = True
            try:
                yield env.timeout(self.next_delay(env.now))
            except simpy.Interrupt:
                pass
            self.waiting = False
            self.check_in()
            if self._busy_until > env.now:  # workload: the sitting itself takes time
                yield env.timeout(self._busy_until - env.now)

    def interrupt(self, reason: str) -> None:
        if self.proc is not None and self.waiting and self.proc is not self.sim.env.active_process:
            self.waiting = False
            self.proc.interrupt(reason)

    # ------------------------------------------------------------ signals
    def on_mail(self, msg) -> None:
        self.received_from[msg.sender] += 1

    def on_acquire(self, rec, first: bool) -> None:
        if not first:
            return
        if "motivated_deletion" in getattr(self.sim, "behavior", ()) and self.id in getattr(self.sim, "motives", {}):
            from simulator.society import storage as _ST  # a declared motive becomes active on learning its trigger
            _ST.on_acquire(self.sim, self.id, rec.fact_id, rec.learned_at)
        claim = self.sim.world.claims.get(rec.fact_id)
        ev = (claim.effect or {}).get("event") if claim is not None else None
        if not ev:
            return
        prof = self.p
        imp = impact(ev, prof, same_org=prof.org is not None and prof.org in ev.get("orgs", ()),
                     same_team=prof.department is not None and prof.department in ev.get("teams", ()),
                     exposure=_EX.of_member(self.sim, prof.org, ev))
        t = rec.learned_at
        self.impacts.append({"claim": rec.fact_id, "t": t, "impact": imp, "channel": rec.channel})
        if imp > self.recent_impact[0] * decay(t - self.recent_impact[1], 12 * 60.0):
            self.recent_impact = (imp, t)
        if imp >= PRIORS["intent_impact"]:
            self._impact_intents(rec.fact_id, claim, ev, imp, t)
        if "work_processes" in getattr(self.sim, "behavior", ()) and self.id in getattr(self.sim, "event_duties", {}):
            from simulator.institutions import work as _W  # the responder learned of it: their duty starts now
            _W.respond(self.sim, self.id, rec.fact_id, claim, ev, t, impact=imp)
        if imp >= PRIORS["disrupt_impact"]:
            for c in self.sim.commitments.C(self.id, t):
                if c.kind == "appointment" and c.deadline is not None and 0 <= c.deadline - t <= 3 * 1440:
                    self.intents.append(Intent("cancel", t, clip(imp + 0.1), c.topics, "personal",
                                               data={"commitment": c.commitment_id}))
        mode = self.act_mode(t)
        duty = _OC.holding(self.sim, self.id, t) if "working_time" in getattr(self.sim, "behavior", ()) else None
        if duty is not None and mode == "off_hours" and _OC.in_remit(duty, claim.category, claim.topics) \
                and imp >= duty["interrupt"]:
            self.interrupt(f"on call ({duty['id']}): impact {imp:.2f} from {rec.fact_id}")
        elif imp >= PRIORS["interrupt"][mode] and mode != "working":
            self.interrupt(f"impact {imp:.2f} from {rec.fact_id}")

    def _impact_intents(self, cid: str, claim, ev: dict, imp: float, t: float) -> None:
        cat = claim.category
        topics = claim.topics
        rels = self.p.relationships
        close = [o for o, r in rels.items() if r.type in ("family", "friend")
                 and (self.p.relevance(o, cat) >= 0.5 or cat in ("crisis", "personal"))]
        if close and cat in ("crisis", "personal", "social"):
            self.intents.append(Intent("check_on", t, clip(imp + 0.15), topics, cat, (cid,), tuple(close)))
        work = [o for o, r in rels.items() if r.type in ("colleague", "manager", "report", "client", "vendor")
                and self.p.relevance(o, cat) >= 0.4]
        if work and self.p.concern_overlap(topics) >= 0.3:
            self.intents.append(Intent("coordinate", t, clip(imp + 0.05), topics, cat, (cid,), tuple(work)))
        self.intents.append(Intent("inform", t, clip(imp * 0.9), topics, cat, (cid,)))

    # ------------------------------------------------------------ queue
    def known_deadline(self, c, t: float) -> float | None:
        return self.sim.known_deadline(self.id, c, t)

    def related_urgency(self, topics, counterpart: str | None, t: float, exclude: str | None = None) -> float:
        u = 0.0
        ts = set(topics)
        for c in self._C:
            if c.commitment_id == exclude or c.kind in ("awaiting_reply", "rsvp"):
                continue
            if (counterpart is not None and c.counterpart == counterpart) or (ts & set(c.topics)):
                u += c.weight * deadline_pressure(self.known_deadline(c, t), t)
        return clip(u)

    def _mail_item(self, msg, t: float, delivered: float) -> Item:
        meta = msg.meta
        topics, cat = tuple(meta.get("topics", ())), meta.get("category", "routine")
        imp = PRIORS["unread_importance"]
        parent = self.sim.messages.get(msg.in_reply_to) if msg.in_reply_to else None
        if parent is not None and parent.sender == self.id:
            imp += PRIORS["reply_to_me_bonus"]
        imp *= decay(t - delivered, PRIORS["mail_half_life_min"])
        rel = relevance(self.p, msg.sender, topics, cat)
        urg = self.related_urgency(topics, msg.sender, t)
        return Item("mail", msg, priority(imp, rel, urg), imp, rel, urg)

    def commitment_deadline(self, c, t: float) -> float | None:
        d = self.known_deadline(c, t)
        soft = c.established_at + PRIORS["soft_reply_deadline_min"]
        if c.kind in ("question", "request") and d is None:
            d = soft
        elif c.kind == "rsvp":
            d = soft if d is None else min(d, soft)
        return d

    def _commitment_item(self, c, t: float) -> Item | None:
        if c.data.get("drafted"):  # answered by a held draft (society/sending.py)
            return None
        if c.data.get("held"):  # read off duty; the decision to answer waits for work (working_time)
            return None
        if c.data.get("in_progress") and not c.data.get("ready"):  # workload: being worked on in focus time
            return None
        if c.data.get("waiting") and _BK.still_waiting(self.sim, self.id, c, t):  # blockers: on someone else
            return None
        if c.kind == "awaiting_reply":
            if self.known_deadline(c, t) is not None and t >= self.known_deadline(c, t):
                return Item("followup", c, priority(0.35, 1.0, 0.0), 0.35, 1.0)
            return None
        nb = c.data.get("not_before")
        if nb is not None and t < nb:
            return None
        if c.kind == "appointment":
            if c.deadline is None or t < c.deadline - 90:
                return None
        deadline = self.commitment_deadline(c, t)
        own = c.weight * deadline_pressure(deadline, t)
        urg = clip(own + self.related_urgency(c.topics, c.counterpart, t, exclude=c.commitment_id))
        imp = PRIORS["commitment_base"] * c.weight
        return Item("commitment", c, priority(imp, 1.0, urg), imp, 1.0, urg)

    def _intent_item(self, it: Intent, t: float) -> Item:
        imp = it.importance * decay(t - it.created, PRIORS["intent_half_life_min"])
        urg = self.related_urgency(it.topics, None, t)
        return Item("intent", it, priority(imp, 1.0, urg), imp, 1.0, urg)

    def items(self, t: float) -> list[Item]:
        out: list[Item] = []
        box = self.sim.mailboxes[self.id]
        if "inbox_triage" in getattr(self.sim, "behavior", ()):
            from simulator.society import inbox as IB
            if self.id in self.sim.__dict__.get("other_due", ()):  # a look into the Other folder, chosen earlier
                for e in IB.inspect_other(self.sim, self.id):
                    self.on_mail(self.sim.messages[e.message_id])
            for e in box.in_view():  # Primary only: the client keeps Other out of the check-in
                msg = self.sim.messages[e.message_id]
                if not IB.glance(self.sim, self.id, msg):
                    e.dismissed = True  # seen in the list view, not opened: never read
                    continue
                out.append(self._mail_item(msg, t, e.delivered_at))
        else:
            for e in box.unread():
                out.append(self._mail_item(self.sim.messages[e.message_id], t, e.delivered_at))
        for act_id, t_del in self.sim.chat_unread.get(self.id, {}).items():
            act = self.sim.acts[act_id]
            imp = 0.5 * decay(t - t_del, PRIORS["mail_half_life_min"])
            rel = relevance(self.p, act.sender, act.topics, act.category)
            urg = self.related_urgency(act.topics, act.sender, t)
            out.append(Item("chat", act, priority(imp, rel, urg), imp, rel, urg))
        for mid, t_read in list(self.deferred.items()):
            it = self._mail_item(self.sim.messages[mid], t, t_read)
            it.kind = "deferred"
            out.append(it)
        for c in self._C:
            it = self._commitment_item(c, t)
            if it is not None:
                out.append(it)
        for intent in self.intents:
            out.append(self._intent_item(intent, t))
        return out

    # ------------------------------------------------------------ check-in
    def threshold(self, mode: str) -> float:
        thr = PRIORS["thresholds"][mode]
        if mode == "off_hours":
            thr -= self.p.traits.off_hours_tolerance
        return thr

    def budget(self, mode: str) -> int:
        b = self.p.traits.attention_budget
        return b if mode == "working" else max(1, b // 3) if mode == "off_hours" else 1

    def check_in(self) -> None:
        sim, t = self.sim, self.sim.env.now
        mode = self.act_mode(t)
        since = 0.0 if self.last_checkin is None else t - self.last_checkin
        for name in ("news", "records"):
            ch = sim.channels.get(name)
            if ch is not None:
                ch.on_checkin(sim, self, t, mode)
        self._C = sim.commitments.C(self.id, t)
        self._spawn_intents(mode, since, t)
        self._spawn_recurring(t)
        self._C = sim.commitments.C(self.id, t)
        thr, budget = self.threshold(mode), self.budget(mode)
        ranked = sorted(self.items(t), key=lambda i: -i.prio)[: 4 * budget + 4]
        wt = "working_time" in getattr(sim, "behavior", ()) and self.activity is not None and mode != "unavailable"
        duty = _OC.holding(sim, self.id, t) if wt else None
        acted = 0
        done = set()
        wl = wt and "workload" in sim.behavior
        wrap = wl and mode == "working" and self._session == "regular" and _WL.in_wrapup(sim, self, t)
        cap = _WL.sitting_min(sim, self.id, "wrapup" if wrap else "glance" if (self._focus or mode != "working")
                              else "desk", t) if wl else None
        self._spent = 0.0
        for item in ranked:
            if acted >= budget or (cap is not None and acted and self._spent >= cap):
                break
            th = self._item_threshold(item, mode, thr, duty) if wt else thr
            if wl and self._focus:
                th = max(th, self.threshold("off_hours"))  # at focused work: only what cannot wait
            if wrap and item.kind in ("deferred", "commitment", "followup"):
                budget = max(budget, acted + 1)  # before leaving: what is owed today is cleared (Pew 2002)
            if self.rng.random() < p_act(item.prio, th):
                if wl and item.kind in ("mail", "deferred", "chat"):
                    ref = item.ref
                    key = getattr(ref, "message_id", None) or getattr(ref, "act_id", None) or item.kind
                    rc = _WL.read_cost_min(sim, self.id, f"{t}:{key}")  # seeded by the message itself
                    self._spent += rc
                    src = sim.acts.get(getattr(ref, "act_id", None)) if item.kind != "chat" else ref
                    if "work_processes" in sim.behavior and src is not None and _W.assigned(src, self.id):
                        _W.charge(sim, self.id, rc)  # v14: reading assigned work is assigned work
                self.handle(item, t, mode, th)
                acted += 1
                done.add(id(item))
                self._C = sim.commitments.C(self.id, t)
        if wl:
            self._busy_until = t + self._spent
        if wt and mode == "off_hours":
            self._acquire(t, [i for i in ranked if i.kind == "mail" and id(i) not in done][:budget])
        if wt and mode == "working" and self._session == "regular":  # back at work: home impulses not acted on lapse
            self.intents = [i for i in self.intents if not i.data.get("home")]
        self._expire(t)
        self.checkins.append((t, mode, acted))
        if acted:
            self.actions.append(t)
        self.last_checkin = t

    def _item_threshold(self, item: Item, mode: str, thr: float, duty: dict | None) -> float:
        """working_time: the acting threshold for one item. On call and off work, the duty's remit is handled at
        the duty's threshold (the working one by default); an evening or weekend session is for one's own work, so
        new mail and new discretionary messages meet the off-duty threshold there."""
        if duty is not None and mode == "off_hours" and self._in_remit(item, duty):
            a = duty.get("act_threshold")
            return float(a) if a is not None else self.threshold("working")
        if item.kind == "intent" and item.ref.data.get("home") and mode == "off_hours":
            return self.threshold("working")  # a personal impulse at home is acted on at home (home_routing)
        held = item.kind == "deferred" and item.ref.message_id in self._held  # read off duty: still new mail
        if mode == "working" and self._session == "extra" and (item.kind not in OWN_WORK_ITEMS or held):
            return self.threshold("off_hours")
        return thr

    def _in_remit(self, item: Item, duty: dict) -> bool:
        r = item.ref
        if item.kind in ("mail", "deferred"):
            return _OC.in_remit(duty, r.meta.get("category"), r.meta.get("topics", ()))
        if item.kind in ("intent", "chat"):
            return _OC.in_remit(duty, getattr(r, "category", None), getattr(r, "topics", ()))
        return _OC.in_remit(duty, None, getattr(r, "topics", ()))

    def _acquire(self, t: float, mail: list) -> None:
        """working_time, off duty: a look at mail. The most pressing unread messages not acted on are read
        (acquired: the reader knows what they say), and the decision to answer waits for the next work session:
        obligations are held (not yet in the queue) and the message waits as read."""
        for item in mail:
            msg = item.ref
            if "inbox_triage" in getattr(self.sim, "behavior", ()):
                from simulator.society import inbox as IB
                if not IB.open_message(self.sim, self.id, msg.message_id):
                    continue
            res = self.sim.read_message(self.id, msg.message_id)
            if res is None:
                continue
            for c in self.sim.commitments.C(self.id, t):
                if c.data.get("message_id") == msg.message_id:
                    c.data["held"] = True
            self._held[msg.message_id] = res
            self.deferred[msg.message_id] = t

    def _poisson(self, lam: float) -> int:
        if lam <= 0:
            return 0
        n, p, limit = 0, 1.0, math.exp(-min(lam, 30))
        while True:
            p *= self.rng.random()
            if p <= limit:
                return n
            n += 1

    def _exposure(self, since: float, t: float) -> tuple[float, float]:
        """Hours of working and off-hours activity in (t - since, t]: the activity level and its complement
        integrated in INTEGRATE_STEP_MIN steps (unavailable periods count for neither)."""
        span = min(since, INTEGRATE_MAX_MIN)
        n = max(1, math.ceil(span / INTEGRATE_STEP_MIN))
        dt = span / n / 60.0
        cal, tz = self.sim.calendar, self.p.schedule.tz
        w = o = 0.0
        for i in range(n):
            ti = t - span + (i + 0.5) * span / n
            if self.p.schedule.unavailable_reason(ti) is not None:
                continue
            local = cal.local(ti, tz)
            lvl = self.activity.level(local)
            w += lvl * dt
            o += max(self.activity.awake(local) - lvl, 0.0) * dt  # intentions form while awake
        return w, o

    def _spawn_intents(self, mode: str, since: float, t: float) -> None:
        if mode == "unavailable" or since <= 0:
            return
        if "intent_integrate" in getattr(self.sim, "behavior", ()) and self.activity is not None:
            w, o = self._exposure(since, t)
            if "work_processes" in self.sim.behavior:
                w = _W.displace(self.sim, self.id, w)  # v14: hours of assigned work leave fewer for discretion
            self._draw_intents(self._poisson(self.p.traits.initiation_rate * w), self.p.intent_mix, "working", t)
            mix = {"social": 1.0} if "offhours_events" in self.sim.behavior else OFF_HOURS_INTENT_MIX
            n0 = len(self.intents)
            self._draw_intents(self._poisson(self.p.traits.initiation_rate * 0.15 * o), mix, "off_hours", t)
            if "working_time" in self.sim.behavior:
                for it in self.intents[n0:]:
                    it.data["home"] = True  # arose off duty: to family and friends
            return
        hours = min(since, 180.0) / 60.0
        rate = self.p.traits.initiation_rate * (1.0 if mode == "working" else 0.15)
        mix = self.p.intent_mix if mode == "working" else OFF_HOURS_INTENT_MIX
        self._draw_intents(self._poisson(rate * hours), mix, mode, t)

    def _draw_intents(self, n: int, mix: dict, mode: str, t: float) -> None:
        kinds, weights = list(mix), list(mix.values())
        # v14 work_processes: for a person placed in a configured institution, the work intents migrate into the
        # processes that cause them (requests -> queues, status updates -> reporting cycles, meeting proposals ->
        # meetings); their share of the spontaneous mix is removed, not redistributed (no quota)
        migrated = (MIGRATED_INTENTS if "work_processes" in getattr(self.sim, "behavior", ())
                    and self.id in getattr(self.sim, "placed", {}) else ())
        for _ in range(n):
            kind = self.rng.choices(kinds, weights)[0]
            if kind in migrated:
                continue
            topic = self._pick_topic(t)
            imp = INTENT_IMPORTANCE.get(kind, 0.4) + (0.15 if kind == "social" and mode == "off_hours" else 0.0)
            self.intents.append(Intent(kind, t, imp, (topic,) if topic else (), "social" if kind == "social"
                                       else "routine"))

    def _pick_topic(self, t: float | None = None) -> str | None:
        """A topic for a spontaneous message: the person's concerns; with v14 `goals`, also what their own open
        obligations are about (G_i: owned process work, requests and tasks), the two weighted equally [E3]."""
        if t is None or "goals" not in getattr(self.sim, "behavior", ()):  # v12 path, unchanged draws
            if not self.p.concerns:
                return None
            topics, ws = zip(*self.p.concerns.items())
            return self.rng.choices(topics, ws)[0]
        w: dict[str, float] = {}
        if self.p.concerns:
            tot = sum(self.p.concerns.values()) or 1.0
            for k, v in self.p.concerns.items():
                w[k] = v / tot
        g = _GO.goal_topics(self, t)
        tot = sum(g.values())
        for k, v in g.items():
            w[k] = w.get(k, 0.0) + v / tot
        if not w:
            return None
        topics, ws = zip(*w.items())
        return self.rng.choices(topics, ws)[0]

    def _spawn_recurring(self, t: float) -> None:
        cal = self.sim.calendar
        for spec in self.recurring:
            local = cal.local(t, self.p.schedule.tz)
            days_ahead = (spec["weekday"] - local.weekday()) % 7
            due_local = (local + _td(days=days_ahead)).replace(hour=int(spec["hour"]),
                                                              minute=int(round((spec["hour"] % 1) * 60)),
                                                              second=0, microsecond=0)
            due = cal.minutes(due_local)
            if due < t:
                due = cal.minutes(due_local + _td(days=7))
            lead = spec.get("lead_days", 1.0) * 1440
            if t < due - lead or (spec["id"], due) in self._recurring_done:
                continue
            self._recurring_done.add((spec["id"], due))
            self.sim.add_commitment(self.id, "task", deadline=due, description=spec["description"],
                                    counterpart=spec.get("counterpart"), topics=tuple(spec.get("topics", ())),
                                    weight=spec.get("weight", 0.6), effort=spec.get("effort", 1),
                                    task=f"{spec['id']}@{int(due)}", not_before=due - lead,
                                    source_event=f"recurring.{spec['id']}")

    def _expire(self, t: float) -> None:
        keep = []
        for it in self.intents:
            age = t - it.created
            if age > PRIORS["drop_after_min"] or it.importance * decay(age, PRIORS["intent_half_life_min"]) < \
                    PRIORS["drop_floor"]:
                continue
            keep.append(it)
        self.intents = keep
        for mid, tr in list(self.deferred.items()):
            if t - tr > PRIORS["drop_after_min"]:
                del self.deferred[mid]
                self._drafts.pop(mid, None)  # a decided reply never written: abandoned
                if self._held.pop(mid, None) is not None:  # read off duty, never taken up at work
                    for c in self.sim.commitments.C(self.id, t):
                        if c.data.get("message_id") == mid:
                            c.data.pop("held", None)

    # ------------------------------------------------------------ handlers
    def handle(self, item: Item, t: float, mode: str, thr: float) -> None:
        self._decided = self._decided_at(item, t)
        try:
            self._handle(item, t, mode, thr)
        finally:
            self._decided = None

    def _at_work(self, t: float) -> bool:
        """At work now: the causal day's acting level is that of work (>= 0.5), else the schedule says working."""
        if self.activity is not None and self.activity.awake_frac is not None:
            return self.activity.level(self.sim.calendar.local(t, self.p.schedule.tz)) >= 0.5
        return self.mode(t) == "working"

    def _decided_at(self, item: Item, t: float) -> float:
        """When the wish or obligation behind the item arose: an intent forming, a commitment taking hold, a
        message read and put off (deferred); mail read now is decided now."""
        if item.kind == "intent":
            return item.ref.created
        if item.kind == "deferred":
            return self.deferred.get(item.ref.message_id, t)
        if item.kind == "commitment":
            return min(item.ref.established_at, t)
        return t

    def _handle(self, item: Item, t: float, mode: str, thr: float) -> None:
        if item.kind == "mail":
            self._handle_mail(item, t, mode, thr)
        elif item.kind == "deferred":
            del self.deferred[item.ref.message_id]
            draft = self._drafts.pop(item.ref.message_id, None)
            if draft is not None:  # compose_later: write what was decided on reading
                draft()
                return
            res = self._held.pop(item.ref.message_id, None)
            if res is not None:  # read off duty (working_time): the decision is made now, at work
                for c in self.sim.commitments.C(self.id, t):
                    if c.data.get("message_id") == item.ref.message_id:
                        c.data.pop("held", None)
                self._after_read(item.ref, item, res, t, mode, thr)
                return
            self._respond(item.ref, item, t, mode, None)
        elif item.kind == "chat":
            act = item.ref
            res = self.sim.channels["chat"].read(self.sim, self.id, act.act_id)
            if res is None:
                return
            if res.perceived_act in OBLIGATING_ACTS:
                for c in self.sim.commitments.C(self.id, t):
                    if c.ref_act == act.act_id and c.resolved_at is None:
                        self._C = self.sim.commitments.C(self.id, t)
                        self._handle_commitment(c, t, mode)
                return
            self._respond_act(act, item, t, mode)
        elif item.kind == "commitment":
            self._handle_commitment(item.ref, t, mode)
        elif item.kind == "followup":
            self._follow_up(item.ref, t)
        elif item.kind == "intent":
            self.intents.remove(item.ref)
            self._run_intent(item.ref, t, mode)

    def _handle_mail(self, item: Item, t: float, mode: str, thr: float) -> None:
        msg = item.ref
        if "inbox_triage" in getattr(self.sim, "behavior", ()):
            from simulator.society import inbox as IB
            if not IB.open_message(self.sim, self.id, msg.message_id):
                return  # opened, skimmed, closed
        res = self.sim.read_message(self.id, msg.message_id)
        if res is None:
            return
        self._after_read(msg, item, res, t, mode, thr)

    def _after_read(self, msg, item: Item, res, t: float, mode: str, thr: float) -> None:
        """What follows reading a message: forward, answer an obligation (or decide not to), respond."""
        self._maybe_forward(self.sim.acts[msg.act_id], tuple(res.understood))
        if res.perceived_act in OBLIGATING_ACTS or res.perceived_act == "propose":
            new = [c for c in self.sim.commitments.C(self.id, t) if c.data.get("message_id") == msg.message_id]
            assigned_work = ("work_processes" in getattr(self.sim, "behavior", ())
                             and _W.assigned(self.sim.acts[msg.act_id], self.id))  # v14: my job, not discretionary
            if new and getattr(self.decision, "gate", False) and not assigned_work:
                # calibrated reply rate: whether this question/request/invitation gets an emailed answer at all
                act = self.sim.acts[msg.act_id]
                s = self.state(item_kind="mail", speech_act=res.perceived_act, sender=msg.sender,
                               n_recipients=len(act.to) + len(act.cc), is_to=self.id in act.to,
                               status="reply" if act.in_reply_to else ("forward" if act.forward_of else "new"),
                               t=t, mode=mode, item=item, topics=act.topics, category=act.category, sent_at=act.t)
                if self.rng.random() >= self.decision.respond(s).p:
                    if (act.intent in ASKING_INTENTS and "blockers" in self.sim.behavior and "direct" in self.sim.channels
                            and self.sim._channel_policy(self.id, "direct", (msg.sender,), t)):
                        # asked for what someone's work needs: no emailed answer means an answer in person or by
                        # phone (the calibrated reply rate counts emailed answers only), off the record
                        for c in new:
                            c.data["reply_channel"] = "direct"
                        new = []  # handled below as owed, through the direct channel
                        for c in self.sim.commitments.C(self.id, t):
                            if c.data.get("message_id") == msg.message_id and c.resolved_at is None:
                                new.append(c)
                    else:
                        new = None
                if new is None:
                    for c in [c for c in self.sim.commitments.C(self.id, t) if c.data.get("message_id") ==
                              msg.message_id and c.resolved_at is None]:
                        if c.kind == "rsvp":
                            self._silent_rsvp(c)
                        else:
                            self.sim.complete_commitment(c, f"unanswered.{self.id}", outcome="unanswered")
                    return
            for c in new:
                if "compose_later" in getattr(self.sim, "behavior", ()) and self.rng.random() < P_DEFER_NEED_REPLY:
                    continue  # read and owed; written at a later check-in (the commitment competes with other work)
                self._C = self.sim.commitments.C(self.id, t)
                ci = self._commitment_item(c, t)
                if ci is not None and self.rng.random() < p_act(ci.prio, thr):
                    self._handle_commitment(c, t, mode)
            return
        self._respond(msg, item, t, mode, res)

    def state(self, *, item_kind: str, speech_act: str | None, sender: str | None, n_recipients: int, is_to: bool,
              status: str, t: float, mode: str, item: Item | None = None, topics=(), category="routine",
              severity: float = 0.0, n_claims: int = 0, forward_candidates: int = 0,
              sent_at: float | None = None) -> DecisionState:
        # hour/weekday describe the message (its send time) when there is one, as in the corpus labels
        local = self.sim.calendar.local(t if sent_at is None else sent_at, self.p.schedule.tz)
        sp = self.sim.profiles.get(sender) if sender else None
        return DecisionState(
            agent_id=self.id, role=self.p.role, archetype=self.p.archetype or self.p.style, item_kind=item_kind,
            speech_act=speech_act,
            sender=sender, sender_role=sp.role if sp else ("automated" if sender else None),
            n_recipients=n_recipients, is_to=is_to, status=status, hour=local.hour, weekday=local.weekday(),
            mode=mode, priority=item.prio if item else 0.0, importance=item.importance if item else 0.0,
            relevance=item.rel if item else 0.0, urgency=item.urg if item else 0.0,
            tie=self.p.tie(sender) if sender else 0.0, prior_a_to_b=self.received_from.get(sender, 0),
            prior_b_to_a=self.sent_to.get(sender, 0), topics=tuple(topics), category=category, severity=severity,
            n_claims=n_claims, forward_candidates=forward_candidates, traits=dict(self.p.traits.__dict__))

    def _severity(self, claims) -> float:
        sev = 0.0
        for c in claims:
            cl = self.sim.world.claims.get(c)
            if cl is not None and cl.effect and "event" in cl.effect:
                sev = max(sev, float(cl.effect["event"].get("severity", 0.0)))
        return sev

    def _respond(self, msg, item: Item, t: float, mode: str, res) -> None:
        self._respond_act(self.sim.acts[msg.act_id], item, t, mode)

    def _respond_act(self, act, item: Item, t: float, mode: str) -> None:
        """Decide what to do with a read (non-obligating) message on any
        channel: reply, forward, defer or ignore."""
        eng = _EN.on(self.sim)  # v11 thread engagement (simulator/society/engagement.py)
        msg = act  # topics, category, recipients and thread refs live on the act as received
        rec = act.receptions.get(self.id)
        understood = tuple(rec.understood) if rec else ()
        perceived = (rec.perceived_act if rec else None) or act.speech_act
        if not eng and rec is not None and rec.role == "list" and perceived in ("acknowledge", "answer", "accept",
                                                                               "decline", "social"):
            return  # an acknowledgement or answer that reached me through a mailing list asks nothing of me
        topics, cat = tuple(act.topics), act.category
        if (act.in_reply_to is not None and perceived in CLOSING_ACTS and (eng or rec is None or rec.role != "list")
                and self.rng.random() < (_EN.p_continue(self.sim, act, self.id, self.p.traits.continue_p) if eng else
                                         p_continue(self.sim, act, self.p.traits.continue_p, self.p.traits.fatigue))):
            # the thread goes on: a closing reply to me draws a follow-up question back
            cc = []
            if self.rng.random() < (_EN.p_reply_all(self.sim, act, self.id, self.p.traits.reply_all) if eng
                                    else self.p.traits.reply_all):
                cc = [r for r in (*msg.to, *msg.cc) if r != self.id and r != msg.sender]
            ch = act.channel if act.channel in ("email", "chat") else "email"
            self._compose(act, lambda: self.send([msg.sender], "question", cc=cc, topics=topics, category=cat,
                                                 in_reply_to=act.act_id, intent="continue", channel=ch))
            return
        fwd = [a for a, w in self.shortlist(cat, topics) if a != msg.sender and a not in msg.to and a not in msg.cc
               and not all(a in self.told.get(c, set()) for c in understood)]
        s = self.state(item_kind="mail", speech_act=perceived, sender=msg.sender,
                       n_recipients=len(msg.to) + len(msg.cc), is_to=self.id in msg.to,
                       status="reply" if act.in_reply_to else ("forward" if act.forward_of else "new"),
                       t=t, mode=mode, item=item, topics=topics, category=cat,
                       severity=self._severity(understood), n_claims=len(understood), forward_candidates=len(fwd),
                       sent_at=act.t)
        d = self.decision.respond(s)
        p_act_ = d.p
        if eng and d.action == "reply" and 0.0 < p_act_ < 1.0:  # a list mail reaches its whole audience
            p_act_ = 1.0 / (1.0 + math.exp(-(math.log(p_act_ / (1.0 - p_act_)) + _EN.reply_odds_shift(self.sim, act))))
        if "inbox_triage" in getattr(self.sim, "behavior", ()) and d.action == "reply":
            from simulator.society import inbox as IB
            p_act_ *= 1.0 - IB.bulk_of(self.sim, self.id, act.message_id)
        if d.action == "ignore" or self.rng.random() >= p_act_:
            return
        if d.action == "defer":
            if act.message_id:
                self.deferred[act.message_id] = t
            return
        if d.action == "forward":
            claims = tuple(c for c in understood if self._shareable(c))
            if not claims:
                return
            ranked = self.decision.recipients(s, [(a, w) for a, w in self.shortlist(cat, topics) if a in fwd], 2)
            if ranked:
                ch = act.channel if act.channel != "email" else "email"
                to_f = [a for a, _ in ranked]
                self._compose(act, lambda: self.send(to_f, "inform", claims=claims, topics=topics, category=cat,
                                                     forward_of=act.act_id, intent="forward", channel=ch))
            return
        to = [msg.sender]
        cc = []
        if self.rng.random() < (_EN.p_reply_all(self.sim, act, self.id, self.p.traits.reply_all) if eng
                                else self.p.traits.reply_all):
            cc = [r for r in (*msg.to, *msg.cc) if r != self.id and r != msg.sender]
        claims: tuple[str, ...] = ()
        if d.speech_act == "social" and self.rng.random() < 0.2:
            claims = (self._personal_plan(),)
        channel = self._pick_channel(s, to, default=act.channel if act.channel in ("email", "chat") else "email")
        sa = d.speech_act or "acknowledge"
        self._compose(act, lambda: self.send(to, sa, cc=cc, claims=claims, topics=topics, category=cat,
                                             in_reply_to=act.act_id, intent="reply", channel=channel))

    def _compose(self, act, write) -> None:
        """Write the decided reply now, or (compose_later, with P_DEFER_REPLY) keep it as a draft: the message
        returns as a deferred item that competes with other work and is written at a later check-in."""
        if ("compose_later" in getattr(self.sim, "behavior", ()) and act.message_id
                and act.message_id not in self.deferred and self.rng.random() < P_DEFER_REPLY):
            self.deferred[act.message_id] = self.sim.env.now
            self._drafts[act.message_id] = write
            return
        write()

    def _reply_cc(self, ref) -> list:
        """The parent's other recipients, kept with the calibrated reply-all probability (reply_cc switch)."""
        if ref is None or "reply_cc" not in getattr(self.sim, "behavior", ()):
            return []
        others = [r for r in (*ref.to, *ref.cc) if r != self.id and r != ref.sender]
        p_ra = (_EN.p_reply_all(self.sim, ref, self.id, self.p.traits.reply_all) if _EN.on(self.sim)
                else self.p.traits.reply_all)
        if others and self.rng.random() < p_ra:
            return others
        return []

    def _handle_commitment(self, c, t: float, mode: str) -> None:
        sim = self.sim
        if c.resolved_at is not None:
            return
        ref = sim.acts.get(c.ref_act) if c.ref_act else None
        # (v14: assigned work that came through the record system is answered there; nothing else obligates there)
        reply_channel = c.data.get("reply_channel") or (
            ref.channel if ref is not None and ref.channel in ("email", "chat", "direct", "workspace") else "email")
        if (c.kind in ("question", "request") and ref is not None and "handoff" in getattr(sim, "behavior", ())
                and c.progress == 0 and "handoff_checked" not in c.data):
            c.data["handoff_checked"] = True
            from simulator.society import conduct as SC
            target = SC.handoff(sim, self.id, ref)
            if target is not None:  # passed to someone the role allows, by the same rule as low fidelity
                self.send([target], c.kind, topics=c.topics, category=ref.category, forward_of=ref.act_id,
                          task=dict(ref.task) if ref.task else None, intent="handoff",
                          channel="direct" if reply_channel == "direct" else "email")
                sim.complete_commitment(c, f"handoff.{self.id}", outcome="handed_off")
                return
        if "blockers" in getattr(sim, "behavior", ()) and c.kind in ("question", "request"):
            if c.data.get("waiting") and _BK.still_waiting(sim, self.id, c, t):
                return
            if self._blocked(c, ref, reply_channel, t):
                return
        if c.kind == "question":
            claims = self.select_claims(c.topics, t, exclude_source=c.counterpart, k=3)
            if c.data.get("unblocked"):  # waited for information: pass on what the colleague said first
                got = _BK.learned_from(self, c, t)
                claims = tuple(dict.fromkeys(got + tuple(claims)))[:3]
            if c.counterpart in sim.mailboxes:  # any agent, full or low fidelity, or an automated identity
                self.send([c.counterpart], "answer", cc=self._reply_cc(ref), claims=claims, topics=c.topics,
                          in_reply_to=c.ref_act, intent="answer", channel=reply_channel)
            if c.resolved_at is None:
                sim.complete_commitment(c, f"handled.{self.id}")
        elif c.kind == "request":
            if "workload" in getattr(sim, "behavior", ()) and not c.data.get("ready") and self._focus_work():
                _WL.effort_h(sim, self.id, c)  # the work takes focus hours (society/workload.py)
                c.data["in_progress"] = True
                if "accepted" not in c.data:
                    c.data["accepted"] = True
                    self.send([c.counterpart], "accept", cc=self._reply_cc(ref), topics=c.topics,
                              in_reply_to=c.ref_act, intent="accept", channel=reply_channel)
                return
            if ("blockers" in getattr(sim, "behavior", ()) and c.data.get("ready") and "approval" not in c.data
                    and not (ref is not None and ref.intent in ASKING_INTENTS)):
                appr = _BK.needs_approval(self, c)
                c.data["approval"] = appr
                if appr:  # the organization reserves this kind of work for approval: the manager reviews it first
                    noun = c.data.get("noun") or c.description or "the work"
                    self.send([appr], "request", topics=c.topics, category=ref.category if ref else "routine",
                              intent="seek_approval", task={"noun": f"approval of {noun}",
                                                            "due": self._due_in_days(t, 1), "effort": 1})
                    _BK.wait_on(self, c, appr, t, "approval", self._last_act_id(appr, t))
                    return
            c.progress = c.effort if c.data.get("ready") else c.progress + 1
            if c.progress >= c.effort:
                noun = c.data.get("noun") or c.description
                cid = sim.originate(self.id, f"{noun[:1].upper() + noun[1:]} from {self.p.name} is ready",
                                    kind="deliverable", topics=c.topics)
                self.send([c.counterpart], "answer", cc=self._reply_cc(ref), claims=(cid,), topics=c.topics,
                          in_reply_to=c.ref_act, intent="deliver", channel=reply_channel)
                if c.resolved_at is None:
                    sim.complete_commitment(c, f"handled.{self.id}")
            elif "accepted" not in c.data:
                self.send([c.counterpart], "accept", cc=self._reply_cc(ref), topics=c.topics, in_reply_to=c.ref_act,
                          intent="accept", channel=reply_channel)
        elif c.kind == "task":
            if "workload" in getattr(sim, "behavior", ()) and not c.data.get("ready") and self._focus_work():
                _WL.effort_h(sim, self.id, c)
                c.data["in_progress"] = True
                return
            c.progress = c.effort if c.data.get("ready") else c.progress + 1
            if c.progress >= c.effort:
                if c.data.get("deliverable"):  # v14 work process: the deliverable goes to the process's recipients
                    cid = sim.originate(self.id, c.data["deliverable"], kind="deliverable", topics=c.topics)
                    to = [a for a in c.data.get("deliver_to") or () if a != self.id and a in sim.mailboxes]
                    out = None
                    if to:
                        out = self.send(to, "inform", claims=(cid,), topics=c.topics,
                                        intent=c.data.get("intent", "proc_deliver"),
                                        channel=c.data.get("medium", "email"), importance=c.weight)
                    sim.complete_commitment(c, f"task.{self.id}")
                    hook = getattr(sim, "work_hooks", {}).pop(c.commitment_id, None)
                    if hook is not None:
                        hook(out)
                    return
                cid = sim.originate(self.id, f"{c.description} is done ({self.p.name})", kind="deliverable",
                                    topics=c.topics)
                if c.counterpart and c.counterpart != self.id:
                    self.send([c.counterpart], "inform", claims=(cid,), topics=c.topics, intent="task_done")
                sim.complete_commitment(c, f"task.{self.id}")
        elif c.kind == "rsvp":
            m = c.data.get("meeting") or {}
            start = m.get("start")
            ok = start is not None and self.mode(start) == "working"
            self.send([c.counterpart], "accept" if ok else "decline", cc=self._reply_cc(ref), topics=c.topics,
                      in_reply_to=c.ref_act, intent="rsvp", channel=reply_channel)
            if ok and "meeting" in sim.channels:
                sim.channels["meeting"].rsvp(sim, m.get("meeting_id"), self.id, True)
            if c.resolved_at is None:
                sim.complete_commitment(c, f"rsvp.{self.id}", outcome="accept" if ok else "decline")
        elif c.kind == "appointment":
            if c.counterpart and "meeting" in sim.channels and c.counterpart in sim.runtimes:
                sim.channels["meeting"].hold(sim, self.id, [c.counterpart], topics=c.topics, category="personal",
                                             purpose=c.description)
            sim.complete_commitment(c, f"appointment.{self.id}")
        else:
            sim.complete_commitment(c, f"handled.{self.id}")

    def _focus_work(self) -> bool:
        """workload: substantive work is done in focus blocks. v14 work_processes: a person whose day holds no
        focus blocks (no workload plan) does the work at the desk, by check-ins as before workload, instead of
        holding it in progress forever."""
        if "work_processes" not in getattr(self.sim, "behavior", ()):
            return True
        return bool(self.sim.__dict__.get("focus", {}).get(self.id))

    def _silent_rsvp(self, c) -> None:
        """Answer a meeting invitation in the calendar without an email
        (the gated, unanswered branch): attendance follows availability."""
        m = c.data.get("meeting") or {}
        start = m.get("start")
        ok = start is not None and self.mode(start) == "working"
        if ok and "meeting" in self.sim.channels:
            self.sim.channels["meeting"].rsvp(self.sim, m.get("meeting_id"), self.id, True)
        self.sim.complete_commitment(c, f"rsvp_silent.{self.id}", outcome="accept" if ok else "decline")

    def _blocked(self, c, ref, reply_channel: str, t: float) -> bool:
        """blockers: before a substantive answer or starting a request, the knowledge it needs. Without any belief
        on the topics, ask the colleague whose work covers them and wait; a request is acknowledged at once. A
        request made to unblock someone else's work is answered with what one has (one hop) [E3]."""
        if c.data.get("dep_checked"):
            return False
        c.data["dep_checked"] = True
        if (ref is not None and ref.intent in ASKING_INTENTS) or _BK.knows_about(self, c.topics, t, c.counterpart):
            return False
        src = _BK.source_for(self, c.topics, exclude=(c.counterpart,))
        if src is None:
            return False
        cat = ref.category if ref is not None else "routine"
        if c.kind == "request" and "accepted" not in c.data:
            c.data["accepted"] = True
            self.send([c.counterpart], "accept", cc=self._reply_cc(ref), topics=c.topics, in_reply_to=c.ref_act,
                      intent="accept", channel=reply_channel)
        if c.kind == "question":
            out = self.send([src], "question", topics=c.topics, category=cat, intent="ask_for_info")
            what = "information"
        else:
            noun = c.data.get("noun") or c.description or "the figures"
            out = self.send([src], "request", topics=c.topics, category=cat, intent="ask_for_input",
                            task={"noun": f"input for {noun}", "due": self._due_in_days(t, 2), "effort": 1})
            what = "input"
        _BK.wait_on(self, c, src, t, what, self._last_act_id(src, t))
        return True

    def _last_act_id(self, to: str, t: float) -> str | None:
        """The act just sent to `to` (for waits on asks made in person)."""
        for a in reversed(list(self.sim.acts.values())[-50:]):
            if a.sender == self.id and to in a.to and abs(a.t - t) < 1e-6:
                return a.act_id
        return None

    def _follow_up(self, c, t: float) -> None:
        if c.resolved_at is not None:  # answered (or abandoned) since the follow-up item was queued
            return
        n = c.data.get("followups", 0)
        if n >= 1 or c.counterpart not in self.sim.mailboxes:
            self.sim.complete_commitment(c, f"followup.{self.id}", outcome="abandoned")
            return
        c.data["followups"] = n + 1
        c.deadline = t + 2 * 1440.0
        self.send([c.counterpart], "question", cc=self._reply_cc(self.sim.acts.get(c.ref_act) if c.ref_act else None),
                  topics=c.topics, in_reply_to=c.ref_act, intent="follow_up")

    # ------------------------------------------------------------ intents
    def shortlist(self, category: str, topics=(), types: tuple[str, ...] | None = None) -> list[tuple[str, float]]:
        out = []
        for other, r in self.p.relationships.items():
            if types is not None and r.type not in types:
                continue
            if other not in self.sim.mailboxes or not self.sim.in_book(self.id, other):
                continue
            w = self.p.relevance(other, category)
            op = self.sim.profiles.get(other)
            if op is not None and topics:
                w = clip(w * (0.6 + 0.4 * op.concern_overlap(topics)))  # what I know of their interests
            out.append((other, w))
        return out

    def _choose(self, kind: str, category: str, topics, k: int = 1, types=None, t: float = 0.0,
                mode: str = "working") -> list[str]:
        sl = self.shortlist(category, topics, types)
        if not sl:
            return []
        s = self.state(item_kind="intent", speech_act=kind, sender=None, n_recipients=0, is_to=True,
                       status="new", t=t, mode=mode, topics=topics, category=category)
        beta = 1.0
        if "recipient_sampling" in getattr(self.sim, "behavior", ()):
            ranked, beta = [(a, w) for a, w in sorted(sl) if w >= RECIPIENT_FLOOR], self.p.traits.recipient_beta
        else:
            ranked = self.decision.recipients(s, sl, max(k * 3, 3))
        if not ranked:
            return []
        # sample within the shortlist, weighted by relevance (seeded)
        chosen: list[str] = []
        pool = list(ranked)
        while pool and len(chosen) < k:
            a = self.rng.choices([x for x, _ in pool], [max(w, 1e-3) ** beta for _, w in pool])[0]
            chosen.append(a)
            pool = [x for x in pool if x[0] != a]
        return chosen

    def _maybe_forward(self, act, understood: tuple[str, ...]) -> None:
        """Forward what I understood to one or two contacts who lack it, at my forward rate."""
        rec = act.receptions.get(self.id)
        if rec is not None and rec.role == "list":
            return
        claims = tuple(c for c in understood if self._shareable(c))
        if not claims or self.rng.random() >= min(self.p.traits.forward_rate, 0.95):
            return
        seen = {act.sender, *act.to, *act.cc}
        pool = [(a, w) for a, w in self.shortlist(act.category, act.topics)
                if a not in seen and a in self.sim.mailboxes and w > 0
                and not all(a in self.told.get(c, set()) for c in claims)]
        to = []
        k = self._n_to(1) if self.p.traits.n_to_dist else 1
        while pool and len(to) < k:
            a = self.rng.choices([x for x, _ in pool], [w for _, w in pool])[0]
            to.append(a)
            pool = [x for x in pool if x[0] != a]
        if to:
            self.send(to, "inform", claims=claims, topics=act.topics, category=act.category, forward_of=act.act_id,
                      intent="forward")

    def _shareable(self, cid: str) -> bool:
        c = self.sim.world.claims.get(cid)
        if c is None:
            return False
        return c.protected is None or c.origin_agent == self.id

    def select_claims(self, topics, t: float, *, exclude_source: str | None = None, k: int = 3,
                      recent_min: float | None = None) -> tuple[str, ...]:
        """Claims I actively believe (B_i), on these topics: freshest first, or sampled by how readily I pass
        each on (Traits.claim_choice)."""
        ts = set(topics)
        tr = self.p.traits
        sampled = tr.claim_choice == "sampled"
        cands = []
        for cid in self.sim.beliefs.B(self.id, t):
            c = self.sim.world.claims.get(cid)
            if c is None or (ts and not ts & set(c.topics)) or not self._shareable(cid):
                continue
            if c.kind in ("meeting",):
                continue
            rec = self.sim.ledger.provenance(self.id, cid)
            if rec is None:
                continue
            if exclude_source and rec.source_agent == exclude_source:
                continue
            if not sampled and recent_min is not None and t - rec.learned_at > recent_min:
                continue
            cands.append((rec.learned_at, cid))
        if sampled:
            # the recall half-life replaces the hard recency window
            sal = getattr(self.sim, "salience", {})
            hl = max(1e-6, float(tr.recall_half_life_days) * 1440.0)
            picked = []
            for learned, cid in sorted(cands):
                lam = float(tr.disclosure) * sal.get(cid, 1.0) * 2.0 ** (-(t - learned) / hl)
                if self.rng.random() < 1.0 - math.exp(-lam):
                    picked.append((lam, cid))
            picked.sort(reverse=True)
            return tuple(cid for _, cid in picked[:k])
        cands.sort(reverse=True)
        return tuple(cid for _, cid in cands[:k])

    def _noun(self, topic: str | None) -> str:
        t = (topic or "project").replace("_", " ")
        pool = self.p.nouns.get(topic or "", []) or DEFAULT_NOUNS
        return self.rng.choice(pool).format(t=t)

    def _due_in_days(self, t: float, days: int, hour: int = 17) -> float:
        cal = self.sim.calendar
        local = cal.local(t, self.p.schedule.tz) + _td(days=days)
        while local.weekday() >= 5:
            local += _td(days=1)
        return cal.minutes(local.replace(hour=hour, minute=0, second=0, microsecond=0))

    def _own_plans(self) -> list[str]:
        """S9: the person's own plans, drawn once from their own derived stream (no other stream is touched): kinds
        their life roles allow (society/workload.life_roles; configs/workload.yaml life.plans), day and part of day
        fixed at the draw. Without a plan catalog, the shared PERSONAL_PLANS."""
        if getattr(self, "_plans", None) is None:
            from simulator.society import workload as WL
            cat = (WL.catalog().get("life") or {}).get("plans")
            if not cat:
                self._plans = list(PERSONAL_PLANS)
                return self._plans
            roles = WL.life_roles(self.sim, self.id)
            pool = list(cat["everyone"])
            if roles["children"]:
                pool += cat.get("children", [])
            if roles["youngest_under6"]:
                pool += cat.get("under6", [])
            r = random.Random(f"{self.sim.run_seed}:plans:{self.id}")
            picks = r.sample(pool, min(int(cat.get("per_person", 4)), len(pool)))
            self._plans = [p.format(day=r.choice(cat["days"]), part=r.choice(cat["parts"])) for p in picks]
        return self._plans

    def _personal_plan(self) -> str:
        return self.sim.originate(self.id, f"{self.p.name.split()[0]} says {self.rng.choice(self._own_plans())}",
                                  kind="personal", topics=("personal",), category="personal")

    def _pick_channel(self, s: DecisionState, to: list[str], default: str = "email") -> str:
        sim = self.sim
        can_call = "call" in sim.channels and len(to) == 1 and (sim.open_addressing or to[0] in sim.phone_book[self.id])
        op = sim.profiles.get(to[0]) if to else None
        can_chat = "chat" in sim.channels and op is not None and op.org is not None and op.org == self.p.org
        if default == "chat" and can_chat and self.rng.random() < 0.8:
            return "chat"
        probs = self.decision.channel(s, can_call=can_call, can_chat=can_chat)
        ch = self.rng.choices(list(probs), list(probs.values()))[0]
        return ch if ch == "email" or ch in sim.channels else "email"

    def _n_to(self, default):
        """To count of a new message: the calibrated distribution when the
        profile has one, else the hand-set count (`default`, maybe a callable)."""
        d = self.p.traits.n_to_dist
        if not d:
            return default() if callable(default) else default
        return self.rng.choices(range(1, len(d) + 1), d)[0]

    def _run_intent(self, it: Intent, t: float, mode: str) -> None:
        sim, kind = self.sim, it.kind
        topic = it.topics[0] if it.topics else None
        if kind == "routine_request":
            to = self._choose(kind, "routine", it.topics, self._n_to(1),
                              ("colleague", "report", "manager", "client", "vendor"), t, mode)
            if to:
                due = self._due_in_days(t, self.rng.choice([1, 2, 3]))
                self.send(to, "request", topics=it.topics, task={"noun": self._noun(topic), "due": due,
                                                                "effort": self.rng.choice([1, 1, 2])},
                          intent=kind)
        elif kind == "fyi":
            claims = self.select_claims(it.topics, t, k=2, recent_min=3 * 1440)
            if not claims:
                claims = self.select_claims((), t, k=1, recent_min=2 * 1440)
            if claims:
                cl = sim.world.claims[claims[0]]
                to = self._choose(kind, cl.category, cl.topics, self._n_to(lambda: self.rng.choice([1, 1, 2])),
                                  t=t, mode=mode)
                to = [a for a in to if sim.ledger.provenance(self.id, claims[0]).source_agent != a
                      and a not in self.told.get(claims[0], set())]
                if to:
                    self.send(to, "inform", claims=claims, topics=cl.topics, category=cl.category, intent=kind,
                              channel=self._pick_channel(self.state(item_kind="intent", speech_act="inform",
                                                                    sender=None, n_recipients=len(to), is_to=True,
                                                                    status="new", t=t, mode=mode), to))
        elif kind in ("question", "chat_ping"):
            to = self._choose(kind, "routine", it.topics, self._n_to(1) if kind == "question" else 1, t=t, mode=mode)
            if to:
                ch = "chat" if kind == "chat_ping" and "chat" in sim.channels else "email"
                self.send(to, "question", topics=it.topics, intent=kind, channel=ch)
        elif kind == "social":
            ties = ("family", "friend") if it.data.get("home") else ("family", "friend", "colleague")
            to = self._choose(kind, "social", ("personal",), 1, ties, t, mode)
            if to:
                claims = (self._personal_plan(),) if self.rng.random() < 0.25 else ()
                self.send(to, "social", claims=claims, topics=("personal",), category="social", intent=kind)
        elif kind == "status_update":
            mgr = self.p.manager or next((o for o, r in self.p.relationships.items() if r.type == "manager"), None)
            if mgr and mgr in sim.mailboxes:
                cid = sim.originate(self.id, self.rng.choice(STATUS_LINES).format(
                    t=(topic or "project").replace("_", " ").capitalize()), kind="deliverable", topics=it.topics)
                self.send([mgr], "inform", claims=(cid,), topics=it.topics, intent=kind)
        elif kind == "schedule_meeting":
            if "meeting" in sim.channels:
                to = self._choose(kind, "routine", it.topics, self.rng.choice([2, 2, 3]),
                                  ("colleague", "report", "manager"), t, mode)
                if to:
                    sim.channels["meeting"].propose(sim, self, to, topics=it.topics, t=t)
        elif kind == "check_on":
            to = list(it.recipients)
            ranked = sorted(to, key=lambda a: -self.p.tie(a))[:2]
            if ranked:
                ch = self._pick_channel(self.state(item_kind="intent", speech_act="question", sender=None,
                                                   n_recipients=1, is_to=True, status="new", t=t, mode=mode),
                                        ranked[:1])
                self.send(ranked[:1], "question", claims=it.claims, topics=it.topics, category=it.category,
                          intent=kind, channel=ch, importance=it.importance)
                if len(ranked) > 1:
                    self.send(ranked[1:], "social", claims=it.claims, topics=it.topics, category=it.category,
                              intent=kind, importance=it.importance)
        elif kind == "coordinate":
            to = sorted(it.recipients, key=lambda a: -self.p.relevance(a, it.category))[:3]
            if to:
                s = self.state(item_kind="intent", speech_act="request", sender=None, n_recipients=len(to),
                               is_to=True, status="new", t=t, mode=mode)
                s.urgency = it.importance
                ch = self._pick_channel(s, to[:1]) if len(to) == 1 else "email"
                self.send(to, "request", claims=it.claims, topics=it.topics, category=it.category, intent=kind,
                          channel=ch, task={"noun": f"your read on what this means for us ({self._noun(topic)})",
                                            "due": t + 4 * 60, "effort": 1}, importance=it.importance)
        elif kind == "inform":
            to = [a for a, w in sorted(self.shortlist(it.category, it.topics), key=lambda x: -x[1]) if w >= 0.35]
            rec = sim.ledger.provenance(self.id, it.claims[0]) if it.claims else None
            to = [a for a in to if (rec is None or rec.source_agent != a)
                  and a not in self.told.get(it.claims[0], set())][:3]
            claims = tuple(c for c in it.claims if self._shareable(c))
            if to and claims:
                self.send(to, "inform", claims=claims, topics=it.topics, category=it.category, intent=kind,
                          importance=it.importance)
        elif kind == "cancel":
            c = sim.commitments.get(it.data.get("commitment"))
            if c is not None and c.resolved_at is None:
                if c.counterpart in sim.mailboxes:
                    self.send([c.counterpart], "decline", topics=c.topics, category="personal", intent="cancel")
                sim.complete_commitment(c, f"cancel.{self.id}", outcome="cancelled")

    # ------------------------------------------------------------ sending
    def send(self, to, speech_act: str, *, cc=(), claims=(), refs=(), topics=(), category: str = "routine",
             channel: str = "email", in_reply_to: str | None = None, forward_of: str | None = None,
             task: dict | None = None, meeting: dict | None = None, intent: str | None = None,
             importance: float = 0.5, decided_at: float | None = None):
        to = tuple(a for a in to if a != self.id)
        if not to:
            return None
        if (self.p.traits.n_to_dist and in_reply_to is None and forward_of is None and channel == "email"
                and intent in TOPUP_INTENTS):
            # calibrated To count of new mail for intents whose recipients are fixed by the handler
            k = self._n_to(1)
            if k > len(to):
                pool = [(a, w) for a, w in self.shortlist(category, topics) if a not in to and w > 0]
                extra = []
                while pool and len(to) + len(extra) < k:
                    a = self.rng.choices([x for x, _ in pool], [w for _, w in pool])[0]
                    extra.append(a)
                    pool = [x for x in pool if x[0] != a]
                to = (*to, *extra)
        # Calibrated Cc (n_cc_dist set) applies P(Cc | new) to every new email, as it was measured;
        # the hand-set rule only to the work intents in CC_INTENTS.
        cc_ok = intent in CC_INTENTS or (self.p.traits.n_cc_dist is not None and intent not in ("follow_up",))
        cc_ok = cc_ok and not (intent or "").startswith("proc_")  # a process names its own recipients (v11)
        if (in_reply_to is None and forward_of is None and channel == "email" and not cc
                and cc_ok and self.rng.random() < self.p.traits.cc_rate):
            wide = "reply_cc" in getattr(self.sim, "behavior", ())
            cands = [o for o, r in self.p.relationships.items()
                     if (r.type not in PERSONAL_TIES if wide else r.type in ("manager", "colleague", "report"))
                     and o not in to and o in self.sim.mailboxes and self.p.relevance(o, category) >= 0.2]
            ncc = self.p.traits.n_cc_dist
            if cands and ncc:  # calibrated Cc count
                k = min(self.rng.choices(range(1, len(ncc) + 1), ncc)[0], len(cands))
                ranked = sorted(cands, key=lambda o: (-self.p.relevance(o, category), o))
                cc = tuple(ranked[:max(k, 1)])
            elif cands:
                if self.p.manager in cands and self.rng.random() < 0.5:
                    cc = (self.p.manager,)
                else:
                    cc = (self.rng.choice(sorted(cands)),)
        cc = tuple(a for a in cc if a != self.id and a not in to)
        if (channel == "email" and "home_routing" in getattr(self.sim, "behavior", ())
                and (category in ("social", "personal") or intent == "check_on")
                and to and all((self.p.relationships.get(r) is not None and self.p.relationships[r].type in PERSONAL_TIES)
                               for r in (*to, *cc))
                and not self._at_work(self.sim.env.now) and "direct" in self.sim.channels
                and self.sim._channel_policy(self.id, "direct", (*to, *cc), self.sim.env.now)):
            channel = "direct"  # written at home to family or friends: a personal account or phone, off the work record
        elif "offchannel" in getattr(self.sim, "behavior", ()):
            from simulator.society import conduct as SC  # off-channel by the same rule as low fidelity
            if channel == "email":
                channel = SC.route(self.sim, self.id, (*to, *cc), intent, claims=claims, forward_of=forward_of,
                                   importance=importance)
            else:  # a channel carried over or chosen by the caller must still be able to carry the act (v11)
                channel = SC.fit(self.sim, self.id, channel, (*to, *cc), intent, claims, forward_of)
        proc = "work_processes" in getattr(self.sim, "behavior", ()) and _W.process_act(self.sim, intent, in_reply_to)
        if "workload" in getattr(self.sim, "behavior", ()) and (channel == "email" or (proc and channel == "workspace")):
            kind = ("ack" if speech_act in ("accept", "acknowledge", "decline") else
                    "deliver" if intent in ("deliver", "task_done") else "answer" if in_reply_to else "new")
            cost = _WL.email_cost_min(self.sim, self.id, kind, f"{self.sim.env.now}:{len(self.actions)}:"
                                                               f"{self._spent:.3f}")
            self._spent += cost
            if proc:  # v14: time on assigned work is time not spent on discretionary messages
                _W.charge(self.sim, self.id, cost)
        act = SemanticAct(act_id=self.sim.nid("act", self.id), sender=self.id, to=to,
                          cc=cc, channel=channel,
                          speech_act=speech_act, claims=tuple(claims), refs=tuple(refs), topics=tuple(topics),
                          category=category, in_reply_to=in_reply_to, forward_of=forward_of, task=task,
                          meeting=meeting, intent=intent, importance=importance,
                          decided_at=decided_at if decided_at is not None else self._decided)
        out = self.sim.submit(act)
        if out is not None:
            for r in act.recipients:
                self.sent_to[r] += 1
                for c in act.claims:
                    self.told.setdefault(c, set()).add(r)
        return out


def _td(**kw):
    from datetime import timedelta
    return timedelta(**kw)
