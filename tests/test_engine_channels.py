"""M3: background channels, observability labels, the closed-world audit interface."""

from __future__ import annotations

from datetime import datetime

from simulator.agents.profile import AgentProfile, Traits, link
from simulator.channels.background import NoisyMeaning, install_channels
from simulator.engine.acts import SemanticAct
from simulator.engine.automated import AutomatedIdentity
from simulator.engine.calendar import Calendar, Schedule
from simulator.engine.simulation import Simulation
from simulator.epistemics.validator import evidence_only_policy
from simulator.slots.extractor import MarkerExtractor
from simulator.slots.writer import Rendered, TemplateWriter
from simulator.tracking.observability import observability

TZ = "America/Chicago"


def at(cal, *a):
    return cal.minutes(datetime(*a))


def office(seed=0, meaning=None, extractor=None):
    cal = Calendar(datetime(2025, 3, 3), tz=TZ)  # Monday
    sim = Simulation(seed=seed, calendar=cal, extractor=extractor)
    install_channels(sim, meaning)
    sched = lambda: Schedule.from_spec(TZ, work="08:00-17:00", sleep="23:00-06:00")  # noqa: E731
    people = {}
    for aid, name in (("ana", "Ana Lopez"), ("ben", "Ben Ortiz"), ("cy", "Cy Park"), ("dee", "Dee Ray")):
        people[aid] = AgentProfile(aid, name, org="acme", tz=TZ, schedule=sched(), concerns={"ops": 0.7},
                                   traits=Traits(initiation_rate=0.0, claim_choice="freshest"))
    link(people["ana"], people["ben"], "colleague")
    link(people["ana"], people["cy"], "colleague")
    link(people["ben"], people["cy"], "colleague")
    for p in people.values():
        sim.add_agent(p)
    sim.open_addressing = False
    sim.add_claim("OPS", "The Thursday pipeline inspection is postponed", topics=("ops",))
    sim.give("ana", "OPS")
    return sim, cal, people


def act(sim, sender, to, **kw):
    return SemanticAct(act_id=sim.nid("act", sender), sender=sender, to=tuple(to), **kw)


def test_call_to_available_callee_transfers_and_answers_within_the_call():
    sim, cal, _ = office()
    sim.give("ben", "OPS")
    out = {}
    sim.at(at(cal, 2025, 3, 3, 10), lambda: out.setdefault("q", sim.submit(
        act(sim, "cy", ["ben"], channel="call", speech_act="question", topics=("ops",)))))
    sim.run(until=at(cal, 2025, 3, 3, 10, 30))
    answers = [a for a in sim.acts.values() if a.in_reply_to == out["q"].act_id]
    assert answers and answers[0].channel == "call" and answers[0].claims == ("OPS",)
    rec = sim.ledger.provenance("cy", "OPS")
    assert rec.channel == "call" and rec.mode == "testimony" and rec.learned_at == at(cal, 2025, 3, 3, 10)
    assert not sim.messages  # nothing rendered
    assert not [c for c in sim.commitments.C("ben", rec.learned_at + 1) if c.kind == "question"]


def test_call_to_sleeping_callee_is_missed_and_falls_back_to_email():
    sim, cal, _ = office()
    out = {}
    sim.at(at(cal, 2025, 3, 4, 2), lambda: out.setdefault("c", sim.submit(
        act(sim, "ana", ["ben"], channel="call", speech_act="inform", claims=("OPS",), topics=("ops",)))))
    sim.run(until=at(cal, 2025, 3, 4, 2, 30))
    assert out["c"].status == "missed"
    assert not sim.ledger.knows("ben", "OPS", at(cal, 2025, 3, 4, 2, 30))
    fallback = [m for m in sim.messages.values() if m.sender == "ana" and "ben" in m.to]
    assert fallback and fallback[0].meta["claims"] == ["OPS"] and "[#" not in fallback[0].body
    assert sim.claim_text("OPS") in fallback[0].body


def test_call_without_a_phone_tie_is_refused_by_channel_ok():
    sim, cal, _ = office()
    out = {}
    sim.at(10, lambda: out.setdefault("c", sim.submit(act(sim, "ana", ["dee"], channel="call", speech_act="social"))))
    sim.run(until=20)
    assert out["c"] is None and sim.rejected[0]["channel_ok"] is False


def test_chat_question_creates_and_closes_commitments_without_text():
    sim, cal, _ = office()
    sim.give("cy", "OPS")
    sim.at(at(cal, 2025, 3, 3, 9), lambda: sim.submit(
        act(sim, "ben", ["cy"], channel="chat", speech_act="question", topics=("ops",))))
    sim.run(until=at(cal, 2025, 3, 3, 16))
    chats = [a for a in sim.acts.values() if a.channel == "chat"]
    assert any(a.sender == "cy" and a.speech_act == "answer" for a in chats)
    rec = sim.ledger.provenance("ben", "OPS")
    assert rec is not None and rec.channel == "chat"
    assert not sim.messages


def test_meeting_reaches_attendees_present_but_not_the_absent():
    sim, cal, people = office()
    people["cy"].schedule.unavailable.append((at(cal, 2025, 3, 3), at(cal, 2025, 3, 8), "vacation"))
    meet = sim.channels["meeting"]
    meet.schedule(sim, "ana", ["ben", "cy"], at(cal, 2025, 3, 3, 10), topics=("ops",))
    sim.run(until=at(cal, 2025, 3, 3, 11))
    m = list(meet.meetings.values())[0]
    assert m.held and set(m.attended) == {"ana", "ben"}
    rec = sim.ledger.provenance("ben", "OPS")
    assert rec.channel == "meeting" and rec.source_agent == "ana"
    assert not sim.ledger.knows("cy", "OPS", at(cal, 2025, 3, 3, 11))


def test_news_reaches_exposed_agents_with_lag_and_waits_for_waking():
    sim, cal, people = office()
    people["dee"].traits.media_habit = 0.0
    t0 = at(cal, 2025, 3, 4, 1)  # 1am
    sim.add_claim("NEWS", "Crude futures fell 6% overnight", t=t0, topics=("ops",), category="market")
    sim.at(t0, lambda: sim.channels["news"].broadcast(sim, "news.1", ["NEWS"], severity=0.4, topics=("ops",), reach=2.0))
    sim.run(until=at(cal, 2025, 3, 4, 18))
    got = {a: sim.ledger.provenance(a, "NEWS") for a in ("ana", "ben", "cy", "dee")}
    assert got["dee"] is None
    for a in ("ana", "ben", "cy"):
        r = got[a]
        if r is not None:
            assert r.channel == "news" and r.mode == "perception"
            assert cal.local(r.learned_at, TZ).hour >= 6  # not perceived while asleep
    assert sum(r is not None for r in got.values()) >= 2


def test_word_of_mouth_reaches_a_contact_who_never_follows_the_news():
    """D9: the world keeps happening outside email. Cy never follows the news but hears it from a colleague."""
    sim, cal, people = office()
    people["cy"].traits.media_habit = 0.0
    people["dee"].traits.media_habit = 0.0  # Dee knows nobody: no news, no word of mouth
    for a in ("ana", "ben"):
        people[a].traits.media_habit = 1.0
    news = sim.channels["news"]
    news.params.update({"tell_p": 1.0, "hop_decay": 1.0, "habit_conc": 0.0})
    t0 = at(cal, 2025, 3, 4, 9)
    sim.add_claim("CRISIS", "A refinery fire shut the Gulf export terminal", t=t0, topics=("ops",), category="crisis")
    sim.at(t0, lambda: news.broadcast(sim, "news.2", ["CRISIS"], severity=1.0, topics=("ops",), reach=1.0))
    sim.run(until=at(cal, 2025, 3, 5, 18))
    cy = sim.ledger.provenance("cy", "CRISIS")
    assert cy is not None and cy.channel == "talk" and cy.mode == "testimony" and cy.source_agent in ("ana", "ben")
    assert sim.ledger.provenance("dee", "CRISIS") is None
    talk = [a for a in sim.acts.values() if a.channel == "talk"]
    assert talk and all(a.intent == "word_of_mouth" for a in talk) and not sim.messages  # untracked, unrendered
    assert sim.uar_report()["unsupported"] == 0


def test_news_reaches_low_fidelity_people():
    sim, cal, people = office()
    lo = AgentProfile("eve", "Eve Lin", org="acme", tz=TZ, concerns={"ops": 0.9}, traits=Traits(media_habit=1.0))
    sim.add_lofi_agent(lo)
    t0 = at(cal, 2025, 3, 4, 9)
    sim.add_claim("MKT", "Crude futures fell 6% overnight", t=t0, topics=("ops",), category="market")
    sim.at(t0, lambda: sim.channels["news"].broadcast(sim, "news.3", ["MKT"], severity=0.5, topics=("ops",)))
    sim.run(until=at(cal, 2025, 3, 6, 9))
    r = sim.ledger.provenance("eve", "MKT")
    assert r is not None and r.channel == "news"


def test_records_watchers_relay_by_email_and_readers_look_up():
    sim, cal, _ = office()
    sim.validator.register_policy("automated", "assertion", evidence_only_policy)
    bot = AutomatedIdentity(sim, "alerts_bot", "Acme Alerts")
    rec = sim.channels["records"]
    rec.add_store(sim, "ops_board", readers=["ben"], writers=["ana"], watchers=["alerts_bot"])
    bot.relay(to=["cy"], topics=("ops",))
    sim.at(at(cal, 2025, 3, 3, 9), lambda: sim.submit(act(sim, "ana", ["ops_board"], channel="records",
                                                          speech_act="inform", claims=("OPS",), topics=("ops",))))
    bad = {}
    sim.at(at(cal, 2025, 3, 3, 9, 5), lambda: bad.setdefault("x", sim.submit(
        act(sim, "ben", ["ops_board"], channel="records", speech_act="inform", claims=(), topics=("ops",)))))
    sim.run(until=at(cal, 2025, 3, 4, 17))
    assert bad["x"] is None  # no write access
    assert sim.ledger.provenance("alerts_bot", "OPS").mode == "record_access"
    notice = [m for m in sim.messages.values() if m.sender == "alerts_bot"]
    assert notice and notice[0].to == ("cy",)
    r = sim.ledger.provenance("ben", "OPS")
    assert r is not None and r.channel == "records" and r.mode == "record_access"


def test_observability_labels_separate_mailbox_from_background_knowledge():
    sim, cal, _ = office()
    sim.add_claim("PRIV", "Ana is interviewing elsewhere", topics=("ops",), protected="employment")
    sim.give("ana", "PRIV")
    sim.at(at(cal, 2025, 3, 3, 9), lambda: sim.submit(
        act(sim, "ana", ["ben"], channel="call", speech_act="inform", claims=("PRIV",), topics=("ops",))))
    sim.at(at(cal, 2025, 3, 3, 9, 30), lambda: sim.submit(
        act(sim, "ana", ["ben"], speech_act="inform", claims=("OPS",), topics=("ops",))))
    sim.run(until=at(cal, 2025, 3, 4, 17))
    labels = observability(sim, "ben")
    assert labels["PRIV"]["label"] == "background_only" and labels["PRIV"]["channels"] == ["call"]
    if "OPS" in labels:
        assert labels["OPS"]["label"] == "mailbox"
    ana = observability(sim, "ana")
    assert ana["OPS"]["label"] == "mailbox"  # in her sent folder


def test_noisy_meaning_on_a_background_channel_registers_misheard_claims():
    sim, cal, _ = office(meaning=NoisyMeaning(p=1.0))
    sim.at(at(cal, 2025, 3, 3, 10), lambda: sim.submit(
        act(sim, "ana", ["ben"], channel="call", speech_act="inform", claims=("OPS",), topics=("ops",))))
    sim.run(until=at(cal, 2025, 3, 3, 10, 5))
    heard = [c for c in sim.ledger.H("ben", at(cal, 2025, 3, 3, 10, 5)) if c != "OPS"]
    assert heard and not sim.world.holds(heard[0], at(cal, 2025, 3, 3, 10, 5))
    assert sim.uar_report()["unsupported"] == 0


class CodenameWriter(TemplateWriter):
    name = "codename_leak"

    def render(self, ctx):
        r = super().render(ctx)
        return Rendered(r.subject, r.body + "PS: Project Bluefin is on hold.\n", self.name)


def test_closed_world_audit_catches_untagged_codenames():
    sim, cal, _ = office(extractor=MarkerExtractor({"Project Bluefin": "BLUEFIN"}))
    sim.add_claim("BLUEFIN", "Project Bluefin is on hold", topics=("ops",))
    sim.writers["ana"] = CodenameWriter()
    sim.at(10, lambda: sim.submit(act(sim, "ana", ["ben"], speech_act="inform", claims=("OPS",))))
    sim.run(until=20)
    log = sim.audit_log[0]
    assert log["outcome"] == "fallback" and log["attempts"][0]["extra_asserted"] == ["BLUEFIN"]
    assert "Bluefin" not in list(sim.messages.values())[0].body
