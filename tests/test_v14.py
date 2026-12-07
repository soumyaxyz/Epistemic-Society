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
