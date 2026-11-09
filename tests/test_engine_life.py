"""M2: calendar time, the life loop and the priority queue, with C_i/B_i wired in."""

from __future__ import annotations

from datetime import datetime

from simulator.agents.profile import AgentProfile, Traits, link
from simulator.engine.acts import SemanticAct
from simulator.engine.calendar import Calendar, Schedule
from simulator.engine.priority import PRIORS, closeness, deadline_pressure, p_act
from simulator.engine.simulation import Simulation
from simulator.slots.decision import DecisionState, RuleDecision, StatisticalDecision

TZ = "America/New_York"


def at(cal, *a):
    return cal.minutes(datetime(*a))


def quiet(**kw) -> Traits:
    return Traits(initiation_rate=0.0, **kw)


def professor_world(seed: int, *, marks_due=None, travel=None, change=None, task_effort=1):
    cal = Calendar(datetime(2025, 2, 28), tz=TZ)  # Friday
    sim = Simulation(seed=seed, calendar=cal)
    sched = Schedule.from_spec(TZ, work="09:00-17:00", sleep="23:00-07:00")
    prof = AgentProfile("prof", "Pat Prof", role="professor", tz=TZ, schedule=sched,
                        concerns={"grades": 0.6, "research": 0.9}, traits=quiet())
    if travel:
        prof.schedule.unavailable.append((at(cal, *travel[0]), at(cal, *travel[1]), "travel"))
    student = AgentProfile("stu", "Sam Student", role="student", tz=TZ, traits=quiet())
    admin = AgentProfile("admin", "Alex Admin", role="registrar", tz=TZ, traits=quiet())
    prof.add_relationship("stu", "student")
    student.add_relationship("prof", "professor")
    link(prof, admin, "colleague")
    for p in (prof, student, admin):
        sim.add_agent(p)
    sim.open_addressing = False
    due0 = at(cal, *(marks_due or (2025, 3, 4, 9)))
    sim.add_claim("DL1", f"Final marks are due {cal.describe(due0, TZ)}", topics=("grades",), category="academic",
                  effect={"deadline": {"task": "marks", "due": due0}})
    sim.give("prof", "DL1")
    sim.give("admin", "DL1")
    if marks_due is not None:
        sim.add_commitment("prof", "task", deadline=at(cal, *marks_due), task="marks", description="Submit final marks",
                           counterpart="admin", topics=("grades",), weight=1.0, effort=task_effort, at=0.0,
                           not_before=at(cal, 2025, 3, 1))  # exams are graded over the weekend
    if change is not None:
        t_change = at(cal, *change)

        def move():
            sim.change_claim("DL1", "DL2", "Final marks are now due Monday 9am", t=t_change, e_origin="exo.dl",
                             topics=("grades",), category="academic",
                             effect={"deadline": {"task": "marks", "due": at(cal, 2025, 3, 3, 9)}})
            sim.give("admin", "DL2", t_change)
            sim.submit(SemanticAct(act_id=sim.nid("act", "admin"), sender="admin", to=("prof",),
                                   speech_act="inform", claims=("DL2",), topics=("grades",), category="academic"))
        sim.at(t_change, move)
    q = {}
    t_q = at(cal, 2025, 3, 2, 10)  # Sunday 10am
    sim.at(t_q, lambda: q.setdefault("act", sim.submit(SemanticAct(
        act_id=sim.nid("act", "stu"), sender="stu", to=("prof",), speech_act="question",
        topics=("grades",), category="academic"))))
    sim.run(until=at(cal, 2025, 3, 5, 12))
    sim.finalize()
    replies = [a for a in sim.acts.values() if a.sender == "prof" and a.in_reply_to == q["act"].act_id]
    return sim, cal, replies


def local_day(cal, t):
    return cal.local(t, TZ).strftime("%a")


def test_ordinary_sunday_email_gets_a_monday_reply():
    days = []
    for seed in range(6):
        sim, cal, replies = professor_world(seed)
        assert replies, f"seed {seed}: no reply at all"
        days.append(local_day(cal, replies[0].t))
    assert days.count("Mon") >= 5, days


def test_sunday_reply_when_a_related_deadline_is_monday_morning():
    days = []
    for seed in range(6):
        sim, cal, replies = professor_world(seed, marks_due=(2025, 3, 3, 9), task_effort=3)
        days.append(local_day(cal, replies[0].t))
    assert days.count("Sun") >= 5, days


def test_unread_deadline_change_means_monday_reply_and_a_missed_deadline():
    for seed in range(4):
        sim, cal, replies = professor_world(seed, marks_due=(2025, 3, 4, 9), task_effort=1,
                                            travel=((2025, 2, 28, 12), (2025, 3, 3, 10)), change=(2025, 2, 28, 13))
        assert local_day(cal, replies[0].t) == "Mon"
        miss = [m for m in sim.missed if m["task"] == "marks"]
        assert len(miss) == 1, (seed, sim.missed)
        m = miss[0]
        assert m["cause"] == "unread_deadline_change"
        assert m["true_due"] == at(cal, 2025, 3, 3, 9) and m["known_due_at_true_due"] == at(cal, 2025, 3, 4, 9)
        assert m["unread_updates"] and m["unread_updates"][0]["claim"] == "DL2"


def test_read_deadline_change_is_met():
    met = 0
    for seed in range(4):
        sim, cal, _ = professor_world(seed, marks_due=(2025, 3, 4, 9), task_effort=1, change=(2025, 2, 28, 13))
        c = [c for c in sim.commitments.all("prof") if c.task == "marks"][0]
        assert sim.known_deadline("prof", c, at(cal, 2025, 3, 1, 12)) == at(cal, 2025, 3, 3, 9)
        met += not [m for m in sim.missed if m["task"] == "marks"]
    assert met >= 3


def test_schedule_modes_and_finite_thresholds():
    cal = Calendar(datetime(2025, 3, 3), tz=TZ)  # Monday
    s = Schedule.from_spec(TZ, work="09:00-17:00", sleep="23:00-07:00")
    assert s.mode(cal, at(cal, 2025, 3, 3, 10)) == "working"
    assert s.mode(cal, at(cal, 2025, 3, 3, 19)) == "off_hours"
    assert s.mode(cal, at(cal, 2025, 3, 3, 3)) == "unavailable"
    assert s.mode(cal, at(cal, 2025, 3, 8, 11)) == "off_hours"  # Saturday
    cal.holidays.add(datetime(2025, 3, 4).date())
    assert s.mode(cal, at(cal, 2025, 3, 4, 11)) == "off_hours"
    # no mode is absolute: a maximal priority clears even the unavailable threshold
    assert all(v < 1.0 for v in PRIORS["thresholds"].values())
    assert p_act(1.0, PRIORS["thresholds"]["unavailable"]) > 0.9
    assert p_act(0.3, PRIORS["thresholds"]["off_hours"]) < 0.01
    assert deadline_pressure(100, 200) == 1.0 and 0 < deadline_pressure(2000, 0) < 1


def test_time_zones_are_local_per_agent():
    cal = Calendar(datetime(2025, 3, 3), tz=TZ)
    houston = Schedule.from_spec("America/Chicago")
    caracas = Schedule.from_spec("America/Caracas")
    t = at(cal, 2025, 3, 3, 8, 45)  # 08:45 New York = 07:45 Houston = 08:45 Caracas
    assert houston.mode(cal, t) == "off_hours" and caracas.mode(cal, t) == "working"


def _crisis_world(seed: int, tracked: tuple[str, ...] = (), hidden: bool = False):
    cal = Calendar(datetime(2025, 3, 3), tz=TZ)
    sim = Simulation(seed=seed, calendar=cal)
    eng = AgentProfile("eng", "Eva Engineer", tz=TZ, city="Houston", concerns={"venezuela": 0.9, "ops": 0.6},
                       ties_places=("Venezuela",), traits=Traits(initiation_rate=0.6))
    mom = AgentProfile("mom", "Maria Mom", tz="America/Caracas", city="Caracas", traits=Traits(initiation_rate=0.3))
    boss = AgentProfile("boss", "Bo Boss", tz=TZ, concerns={"ops": 0.8}, traits=Traits(initiation_rate=0.6))
    barber = AgentProfile("barber", "Bert Barber", tz=TZ, traits=Traits(initiation_rate=0.2))
    loner = AgentProfile("loner", "Lou Loner", tz=TZ, traits=Traits(initiation_rate=0.5), concerns={"ops": 1.0})
    link(eng, mom, "family")
    link(eng, boss, "manager")
    link(eng, barber, "service_provider")
    for p in (eng, mom, boss, barber, loner):
        p.tracked = p.agent_id in tracked
        sim.add_agent(p)
    sim.add_claim("OPS1", "The Gulf platform resupply moved to Thursday", topics=("ops",))
    for a in ("eng", "boss"):
        sim.give(a, "OPS1")
    if hidden:
        sim.add_claim("SECRET", "Loner's private project is cancelled", topics=("ops",))
        sim.give("loner", "SECRET")
    sim.add_commitment("eng", "appointment", deadline=at(cal, 2025, 3, 6, 18), description="haircut",
                       counterpart="barber", topics=("personal",), weight=0.5, at=0.0)
    t_crisis = at(cal, 2025, 3, 5, 3)  # 3am Wednesday
    sim.add_claim("CRISIS", "A major earthquake struck Caracas overnight", t=t_crisis, topics=("venezuela",),
                  category="crisis", effect={"event": {"severity": 0.95, "scope": "city", "places": ["Caracas",
                                                                                                    "Venezuela"]}})
    sim.at(t_crisis + 5, lambda: [sim.give(a, "CRISIS", t_crisis + 5, channel="news") for a in ("eng", "barber")])
    sim.run(until=at(cal, 2025, 3, 8))
    sim.finalize()
    return sim, cal, t_crisis


def test_high_impact_interrupts_sleep_and_targets_family_not_the_barber():
    sim, cal, t0 = _crisis_world(0)
    to_mom = [a for a in sim.acts.values() if a.sender == "eng" and "mom" in a.to and a.t >= t0]
    assert to_mom and to_mom[0].t - t0 < 4 * 60, "family contacted within hours of a 3am disaster"
    assert "CRISIS" in to_mom[0].claims
    to_barber = [a for a in sim.acts.values() if a.sender == "eng" and "barber" in a.to and a.t >= t0]
    assert not [a for a in to_barber if a.intent == "check_on"]
    # the shared appointment is what triggers contact with the barber: a cancellation
    assert [a for a in to_barber if a.intent == "cancel" and a.speech_act == "decline"]
    assert sim.uar_report()["unsupported"] == 0


def _trace(sim, agents):
    return [(a.sender, a.to, a.cc, round(a.t, 6), a.speech_act, a.channel, a.claims, a.intent)
            for a in sorted(sim.acts.values(), key=lambda a: (a.t, a.act_id)) if a.sender in agents]


def test_noninterference_tracking_changes_nothing():
    a, _, _ = _crisis_world(3, tracked=())
    b, _, _ = _crisis_world(3, tracked=("eng", "boss"))
    assert _trace(a, {"eng", "boss", "mom", "barber", "loner"}) == _trace(b, {"eng", "boss", "mom", "barber", "loner"})
    assert [m.body for m in a.messages.values()] == [m.body for m in b.messages.values()]


def test_noninterference_hidden_world_difference_outside_the_view():
    a, _, _ = _crisis_world(4, hidden=False)
    b, _, _ = _crisis_world(4, hidden=True)
    view = {"eng", "boss", "mom", "barber"}
    assert _trace(a, view) == _trace(b, view)


def test_spontaneous_traffic_is_mostly_non_fact_and_threads():
    sim, cal, _ = _crisis_world(1)
    acts = [a for a in sim.acts.values() if a.channel == "email"]
    assert len(acts) > 20
    non_fact = sum(1 for a in acts if not a.claims or all(sim.world.claims[c].kind != "fact" for c in a.claims))
    assert non_fact / len(acts) > 0.4
    assert any(a.in_reply_to for a in acts)


def _state(**kw):
    base = dict(agent_id="a", role="staff", archetype="neutral", item_kind="mail", speech_act="social",
                sender="b", sender_role="staff", n_recipients=1, is_to=True, status="new", hour=10, weekday=1,
                mode="working", priority=0.5, importance=0.4, relevance=0.6, urgency=0.0, tie=0.7, prior_a_to_b=3,
                prior_b_to_a=2, traits={"responsiveness": 1.0, "forward_propensity": 0.3})
    base.update(kw)
    return DecisionState(**base)


def test_decision_models_rule_and_statistical():
    rule, stat = RuleDecision(), StatisticalDecision()
    d = rule.respond(_state())
    assert d.action == "reply" and d.speech_act == "social"
    assert rule.respond(_state(speech_act="inform", severity=0.8, forward_candidates=2, n_claims=1)).action == "forward"
    assert rule.respond(_state(speech_act="acknowledge")).action == "ignore"
    hi = stat.p_reply(_state(tie=0.9, mode="working"))
    lo = stat.p_reply(_state(tie=0.0, mode="unavailable", prior_b_to_a=0))
    assert 0 < lo < hi < 1
    custom = StatisticalDecision({"intercept": 5.0, "weights": {}})
    assert custom.p_reply(_state()) > 0.99
    assert rule.recipients(_state(), [("x", 0.9), ("y", 0.1), ("z", 0.5)], 2) == [("x", 0.9), ("z", 0.5)]


def test_closeness_combines_scope_concern_place_and_people():
    p = AgentProfile("eng", tz=TZ, city="Houston", concerns={"oil_price": 0.9}, ties_places=("Venezuela",))
    p.add_relationship("mom", "family")
    assert closeness({"scope": "world", "topics": []}, p) == PRIORS["scope_closeness"]["world"]
    assert closeness({"scope": "world", "topics": ["oil_price"]}, p) == 0.9
    assert closeness({"scope": "city", "places": ["Venezuela"]}, p) == 1.0
    assert closeness({"scope": "personal", "affected": ["mom"]}, p) == 0.9
