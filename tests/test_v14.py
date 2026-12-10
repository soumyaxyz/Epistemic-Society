"""Engine v14 (2026-12-07 consolidated plan): work processes, goals, world conditions, writer context, delivered vs
stored. Engineering correctness only; nothing here compares to Enron."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from simulator.engine.life import BEHAVIOR_V12, BEHAVIOR_V14, MIGRATED_INTENTS
from simulator.institutions import work as W
from simulator.scenario import timeline as TL
from simulator.scenario.calibration import apply_calibration
from simulator.scenario.loader import build, load_spec
from simulator.slots import persona as PS

ROOT = Path(__file__).resolve().parents[1]
WORLDS = {"gulfstar": "simulator/scenario/scenarios/gulfstar_2026_staffed.yaml",
          "academia": "simulator/scenario/scenarios/academic_va_2026_staffed.yaml",
          "meridian": "simulator/scenario/scenarios/meridian_2001_staffed.yaml"}


def spec_for(path, behavior=BEHAVIOR_V14, seed=1000, extra=None):
    spec = load_spec(ROOT / path)
    spec["calibration"] = {**(spec.get("calibration") or {}), "profile": "enron_v10", "archetypes": "off"}
    spec["generation"] = {**(spec.get("generation") or {}), "behavior": sorted(behavior), "seed": seed}
    if extra:
        spec.update(extra)
    return apply_calibration(spec)


def simulate(path, days=14, **kw):
    res = build(spec_for(path, **kw), seed=7, days=days)
    res.sim.run(until=res.end, plan_from=0.0)
    return res


@pytest.fixture(scope="module", params=sorted(WORLDS), ids=sorted(WORLDS))
def run(request):
    return simulate(WORLDS[request.param])


def plog(sim, step=None):
    return [r for r in sim.__dict__.get("process_log", []) if step is None or r["step"] == step]


# ------------------------------------------------------------------ work processes
def test_work_processes_install_and_produce_acts(run):
    assert plog(run.sim, "install"), "no work process installed"
    intents = Counter(a.intent for a in run.sim.acts.values())
    assert any(k and k.startswith("proc_") and k not in W.ASSIGNED_INTENTS | {"proc_escalate"} for k in intents)


def test_migrated_intents_absent_for_placed_people(run):
    sim = run.sim
    placed = set(getattr(sim, "placed", {}))
    bad = [a for a in sim.acts.values() if a.sender in placed and a.intent in MIGRATED_INTENTS]
    assert not bad, f"{len(bad)} migrated intents still sent by placed people"


def test_cycle_tasks_open_only_at_lead(run):
    sim = run.sim
    for r in plog(sim, "cycle_open"):
        assert r["t"] <= r["due"] + 1e-6


def test_escalation_only_for_unanswered_email_requests(run):
    sim = run.sim
    for a in sim.acts.values():
        if a.intent != "proc_escalate":
            continue
        assert a.channel in ("email",)
        assert a.cc, "an escalation copies the handler"


def test_circulation_steps_follow_previous_delivery(run):
    sim = run.sim
    for r in plog(sim, "review_request"):
        prior = [x for x in plog(sim, "circulation_start") if x["agent"] == r["agent"] and x["t"] <= r["t"]]
        assert prior, "a review request without a started circulation"


def test_event_response_requires_acquisition(run):
    sim = run.sim
    for r in plog(sim, "event_response"):
        ev = r["event"]
        known = [c for c in sim.world.claims if sim.ledger.knows(r["agent"], c, r["t"] + 1e-6)
                 and ((sim.world.claims[c].effect or {}).get("event") is not None)]
        assert known, f"{r['agent']} responded to {ev} without holding any event claim"


# ------------------------------------------------------------------ world conditions
def test_timeline_files_load_with_sources():
    ev, cond = TL.load_files({"timeline_files": ["simulator/scenario/timelines/houston_2001.yaml"]}, ROOT, "2001-08-03",
                             "2001-09-05")
    assert cond and all(c["source"]["url"].startswith("https://") for c in cond.values())
    for e in ev:
        assert e["source"]["kind"] in ("noaa_ghcnd", "fred")
        assert e["claims"] and e["claims"][0]["content"]


def test_world_conditions_in_state_and_event_sources(run):
    sim = run.sim
    assert getattr(sim.world, "conditions", None), "no conditions in W(t)"
    src = sim.event_sources
    assert src and all(isinstance(v, dict) and v.get("kind") for v in src.values())


def test_timeline_is_deterministic():
    a = TL.load_files({"timeline_files": ["simulator/scenario/timelines/houston_2025.yaml"]}, ROOT, "2025-12-05", "2026-01-17")
    b = TL.load_files({"timeline_files": ["simulator/scenario/timelines/houston_2025.yaml"]}, ROOT, "2025-12-05", "2026-01-17")
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


# ------------------------------------------------------------------ writer context
def test_persona_reads_only_the_senders_side(run):
    sim = run.sim
    acts = [a for a in sim.acts.values() if a.channel == "email" and a.sender in sim.runtimes][:200]
    assert acts
    for a in acts:
        ps = PS.persona(sim, a)
        assert ps["name"] == sim.profiles[a.sender].name
        assert len(ps["recipients"]) == len(a.to)
        txt = PS.context_text(ps, None)
        assert "adds no facts" in txt


def test_prompt_facts_identical_with_and_without_context():
    from simulator.evaluation.writer_grid import sim_prompt
    base = sim_prompt("new", "inform", "A B", ["C D"], ["X happened"])
    ctx = sim_prompt("new", "inform", "A B", ["C D"], ["X happened"], context="\n\nAbout the sender: ...")
    tail = base.split("It must convey", 1)[1]
    assert tail in ctx


# ------------------------------------------------------------------ delivered vs stored
def test_no_deletion_without_motive(run):
    sim = run.sim
    assert sim.deletion_log == []
    assert not any(getattr(e, "deleted_at", None) for mb in sim.mailboxes.values() for e in mb.entries)


def test_motivated_deletion_after_trigger_only():
    spec_path = WORLDS["meridian"]
    base = simulate(spec_path, days=7)
    sim0 = base.sim
    who = sorted(a for a in base.tracked if a in sim0.runtimes)[0]
    ev = next(e for e in load_spec(ROOT / spec_path)["timeline"] if e.get("channel") == "news")
    trig = ev["claims"][0]["id"]
    motive = {"motives": [{"id": "test_motive", "who": [who], "trigger": trig,
                           "topics": ["deals", "positions", "regulatory", "market_data"], "delay_h": [1, 2]}]}
    res = simulate(spec_path, days=7, extra=motive)
    sim = res.sim
    rec = sim.ledger.provenance(who, trig)
    if rec is None:
        assert sim.deletion_log == []
        return
    for row in sim.deletion_log:
        assert row["agent"] == who and row["t"] >= rec.learned_at
        msg = sim.messages[row["message_id"]]
        assert sim.mailboxes[who].entry(row["message_id"], row["folder"]).delivered_at <= rec.learned_at
        assert msg.message_id in sim.messages  # delivered record keeps it


# ------------------------------------------------------------------ reproducibility
def _digest(sim) -> str:
    h = hashlib.sha256()
    for a in sorted(sim.acts.values(), key=lambda a: a.act_id):
        h.update(f"{a.act_id}|{a.t:.4f}|{a.sender}|{a.to}|{a.intent}|{a.claims}".encode())
    return h.hexdigest()


def test_v14_replay_is_deterministic():
    a = simulate(WORLDS["academia"], days=7)
    b = simulate(WORLDS["academia"], days=7)
    assert _digest(a.sim) == _digest(b.sim)


def test_v12_unchanged_by_v14_code():
    """v12 runs must not see any v14 mechanism (the switches are off)."""
    res = simulate(WORLDS["academia"], days=7, behavior=BEHAVIOR_V12)
    sim = res.sim
    assert not any((a.intent or "").startswith(("proc_queue", "proc_deliver", "proc_escalate", "proc_review"))
                   for a in sim.acts.values())
    assert not getattr(sim.world, "conditions", None)


# ------------------------------------------------------------------ step 1b: observation, displacement, queues
def test_observation_gated_by_place_and_work_feed(run):
    from simulator.society import observation as OB
    sim = run.sim
    n = 0
    conds = sim.world.conditions  # the source of observation: the series of W(t)
    by_kind = {}
    for c in conds.values():
        by_kind.setdefault(c["kind"], set()).update(OB.observers(sim, c))
    for recs in sim.ledger._records.values():
        for r in recs:
            if r.channel != "observation":
                continue
            n += 1
            kind = "weather" if sim.world.claims[r.fact_id].category == "weather" else "market"
            assert r.agent_id in by_kind.get(kind, set())
            p = sim.profiles[r.agent_id]
            if kind == "weather":
                assert p.city  # a person without a declared city observes no local weather
    plan = sim.__dict__.get("observation_plan") or {}
    assert n <= sum(plan.values())


def test_displacement_consumes_exposure():
    from types import SimpleNamespace
    sim = SimpleNamespace()
    W.charge(sim, "a", 90.0)
    assert W.displace(sim, "a", 1.0) == 0.0  # 1.5 h owed, 1 h of exposure: none left
    assert abs(W.displace(sim, "a", 1.0) - 0.5) < 1e-9  # the remaining 0.5 h carried over
    assert W.displace(sim, "a", 1.0) == 1.0
    assert abs(sim.__dict__["displaced_hours"]["a"] - 1.5) < 1e-9


def test_queue_resolved_implies_acknowledged(run):
    items = run.sim.__dict__.get("queue_items") or {}
    assert items
    for rec in items.values():
        if rec["resolved_t"] is not None:
            assert rec["ack_t"] is not None and rec["ack_t"] <= rec["resolved_t"]
    for q in W.queue_summary(run.sim)["queues"]:
        assert q["resolved_share"] <= q["acknowledged_share"]


def test_workspace_assigned_work_obligates(run):
    sim = run.sim
    ws = {a.act_id: a for a in sim.acts.values() if a.intent == "proc_queue" and a.channel == "workspace"}
    if not ws:
        pytest.skip("no record-system queue in this world")
    held = [c for c in sim.commitments.all() if c.ref_act in ws]
    assert held and all(c.agent_id in ws[c.ref_act].to for c in held)
    assert not any(a.channel == "email" for a in sim.acts.values() if a.in_reply_to in ws)


def test_focus_time_shared_among_pressing_items():
    from types import SimpleNamespace
    from simulator.epistemics.commitments import Commitment
    from simulator.society import workload as WL
    sim = SimpleNamespace(run_seed=1, acts={}, behavior=("work_processes",))
    big = Commitment("a", "task", 0.0, "x", commitment_id="c1", deadline=100.0, data={"effort_h": 50.0})
    small = Commitment("a", "task", 0.0, "x", commitment_id="c2", deadline=900.0, data={"effort_h": 0.25})
    later = Commitment("a", "task", 0.0, "x", commitment_id="c3", deadline=9000.0, data={"effort_h": 1.0})
    WL._accrue_shared(sim, "a", [big, small, later], 1.0, 500.0)
    assert small.data.get("ready")  # not starved by the large overdue item
    assert abs(big.data["hours_done"] - 0.75) < 1e-9
    assert later.data.get("hours_done", 0.0) == 0.0


def test_v14_voice_never_uses_enron_cards(run):
    from simulator.slots.writer import draw_voice
    sim = run.sim
    assert sim.voice_params.get("source") == "archetype"
    for a in sorted(sim.runtimes)[:50]:
        v = sim.voice_of(a)
        assert v["base"] == "society", v["base"]
    w = {"verbosity": 1.0, "greeting": 0.4, "signoff": 0.5, "questions": 1.0}
    assert draw_voice(1, "x", "enron_low-signoff_rate_1", {"source": "archetype"}, writing=w)["base"] == "society"
    with pytest.raises(ValueError):  # no in-code prior: a v14 voice needs the scenario's writing form
        draw_voice(1, "x", "neutral", {"source": "archetype"})
    assert draw_voice(1, "x", "neutral", {"source": "enron_cards"})["base"].startswith("enron_")


def test_v14_voice_is_the_role_x_style_cross_and_follows_the_scenario(run):
    """Every person's writing form is the scenario's base form for their context times their personal style draw:
    people differ, the scenario's base moves everyone, and an archetype multiplier moves only its organizations."""
    from simulator.society import conduct as SC
    from simulator.society import styles as S
    sim = run.sim
    people = [a for a in sorted(sim.runtimes) if (sim.profiles[a].society or {}).get("writing")]
    assert len(people) >= 20
    vs = [sim.voice_of(a) for a in people]
    assert len({round(v["verbosity"], 3) for v in vs}) > len(vs) // 2
    assert len({round(v["greeting"], 3) for v in vs}) > len(vs) // 2
    base = {"base": {"verbosity": 1.0, "greeting": 0.3, "signoff": 0.6, "questions": 1.0}}
    sty = S.draw("steady", "k")
    one = SC.writing_cross(base, "hospital", None, None, sty)
    two = SC.writing_cross({**base, "base": {**base["base"], "verbosity": 2.0}}, "hospital", None, None, sty)
    assert abs(two["verbosity"] / one["verbosity"] - 2.0) < 1e-6
    shifted = SC.writing_cross({**base, "by_archetype": {"hospital": {"greeting": 3.0}}}, "hospital", None, None, sty)
    other = SC.writing_cross({**base, "by_archetype": {"hospital": {"greeting": 3.0}}}, "bank", None, None, sty)
    assert shifted["greeting"] > one["greeting"] and other == one
    assert SC.writing_cross(None, "hospital", None, None, sty) is None


def test_manner_file_is_written_once_and_used_by_every_backend(tmp_path):
    """Interim rule: one fixed model writes each person's manner lines once; the file is tagged with model and date;
    a run with --manner-file takes the lines from it and never asks its own writer model."""
    from types import SimpleNamespace
    from simulator.slots import manner_cache as MC
    calls = []

    def fake(url, model, prompt, max_tokens, seed, no_think=False):
        calls.append(prompt)
        return {"text": f"writes like person {len(calls)}"}
    scen = ROOT / WORLDS["academia"]
    d = MC.make(scen, [1000, 1000], fake, "http://x", "pkg-sim", "Fixed/Model-1", date="2026-12-07")
    rows = d["manners"]["1000"]
    assert rows and d["calls"] == len(rows) == len(calls)  # the repeated seed costs no second call
    assert d["model"] == "Fixed/Model-1" and d["date"] == "2026-12-07"
    p = tmp_path / "m.json"
    p.write_text(json.dumps(d))
    mf = PS.load_manners(p)
    agent, row = next(iter(rows.items()))
    fields = MC.fields_for(scen, 1000)[agent]  # what the run's persona carries for this person
    assert PS.manner_prompt(fields) == row["prompt"]

    def never(*a, **k):
        pytest.fail("the writer model is not asked when a manner file is given")
    for backend in ("backend-a", "backend-b"):
        sim = SimpleNamespace(manner_file=mf)
        text = PS.manner(sim, agent, fields, chat=never, url="http://y", model=backend, seed=1000)
        assert text == row["text"]
        assert sim.manner_log[0]["status"] == "ok" and sim.manner_log[0]["model"] == "Fixed/Model-1"
    sim = SimpleNamespace(manner_file=mf)
    assert PS.manner(sim, agent, {"title": "astronaut"}, seed=1000) is None
    assert sim.manner_log[0]["status"] == "prompt mismatch"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**d, "model": ""}))
    with pytest.raises(ValueError):
        PS.load_manners(bad)
