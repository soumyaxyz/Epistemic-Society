"""Engine v11 institutional processes (simulator/institutions): meeting series."""
from __future__ import annotations

from collections import Counter, defaultdict

import pytest

from simulator.engine.life import BEHAVIOR_V10, BEHAVIOR_V11
from simulator.institutions import engine as E
from simulator.institutions import participation as P
from simulator.scenario.calibration import apply_calibration
from simulator.scenario.loader import build, load_spec

WORLDS = {"gulfstar": "simulator/scenario/scenarios/gulfstar_2026.yaml",
          "academia": "simulator/scenario/scenarios/academic_va_2026.yaml",
          "meridian": "simulator/scenario/scenarios/meridian_2001.yaml"}


def calibrated(path, behavior=BEHAVIOR_V11, seed=1000):
    spec = load_spec(path)
    spec["calibration"] = {**(spec.get("calibration") or {}), "profile": "enron_v6", "archetypes": "sampled"}
    spec["generation"] = {**(spec.get("generation") or {}), "behavior": sorted(behavior), "seed": seed}
    return apply_calibration(spec)


@pytest.fixture(scope="module", params=sorted(WORLDS), ids=sorted(WORLDS))
def run(request):
    res = build(calibrated(WORLDS[request.param]), seed=7, days=21)
    res.sim.run(until=res.end, plan_from=0.0)
    return res


def steps(sim, step):
    return [r for r in sim.__dict__.get("process_log", []) if r["step"] == step]


def test_every_world_runs_its_institutions_processes(run):
    rec = run.processes
    assert rec["organizations"], "no organization got a process configuration"
    assert sum(o["instances"] for o in rec["organizations"].values()) > 0
    assert steps(run.sim, "hold")


def test_obligation_orders_attendance(run):
    by = defaultdict(list)
    for r in steps(run.sim, "decide"):
        if r["outcome"] not in ("absent_unavailable", "regrets_unavailable") and not r.get("conflict"):
            by[r["obligation"]].append(r["outcome"] in ("attend",))
    rates = {k: sum(v) / len(v) for k, v in by.items() if len(v) >= 20}
    for hi, lo in (("mandatory", "expected"), ("expected", "optional"), ("mandatory", "optional")):
        if hi in rates and lo in rates:
            assert rates[hi] > rates[lo], rates


def test_silence_is_for_optional_and_regrets_for_required(run):
    out = Counter((r["obligation"], r["outcome"]) for r in steps(run.sim, "decide"))
    req_regrets = out[("expected", "regrets")] + out[("expected", "delegated")]
    req_silent = out[("expected", "silent_skip")]
    opt_regrets, opt_silent = out[("optional", "regrets")], out[("optional", "silent_skip")]
    if req_regrets + req_silent >= 10 and opt_regrets + opt_silent >= 10:
        assert req_regrets / (req_regrets + req_silent) > opt_regrets / (opt_regrets + opt_silent)


def test_calendar_items_are_not_conversations(run):
    sim = run.sim
    cal = {a.act_id for a in sim.acts.values() if (a.intent or "") in E.CALENDAR_INTENTS}
    for a in sim.acts.values():
        if a.in_reply_to in cal:  # only the process answers a calendar item, with a calendar response
            assert a.intent in ("proc_accept", "proc_decline"), (a.intent, a.speech_act)


def test_only_people_present_acquire_what_is_discussed(run):
    sim = run.sim
    for h in steps(sim, "hold"):
        if not h["held"]:
            continue
        present = set(h["present"])
        acts = [a for a in sim.acts.values() if a.intent == "proc_meeting" and a.t == h["t"] and a.sender in present]
        for a in acts:
            assert set(a.receptions) <= present
            for r, rec in a.receptions.items():
                for c in rec.understood:
                    if c in sim.world.claims:
                        assert sim.ledger.provenance(r, c) is not None


def test_cancelled_occurrences_are_not_held(run):
    sim = run.sim
    cancelled = {r["occurrence"] for r in steps(sim, "cancel")}
    held = {r["occurrence"] for r in steps(sim, "hold") if r["held"]}
    assert not cancelled & held


def test_deputies_attend_and_report_back(run):
    sim = run.sim
    held = {r["occurrence"]: r for r in steps(sim, "hold")}
    for r in steps(sim, "decide"):
        if r["outcome"] == "delegated" and r["occurrence"] in held and held[r["occurrence"]]["held"]:
            h = held[r["occurrence"]]
            assert r["deputy"] in h["deputies"]


def test_action_items_become_commitments(run):
    sim = run.sim
    ai = steps(sim, "action_item")
    full = [r for r in ai if r["agent"] in sim.runtimes]
    if full:
        tasks = [c for c in sim.commitments.all() if c.kind == "task" and (c.source_event or "").startswith("process.")]
        assert tasks


def test_no_unsupported_assertions(run):
    assert run.sim.uar_report()["unsupported"] == 0


def test_obligation_is_never_an_institution_property():
    for arch in ("hospital", "university", "energy_trading"):
        cfg = E.load_config(arch)
        for proc in cfg["processes"]:
            for part in (proc.get("parts") or {}).values():
                assert part.get("obligation", "expected") in P.LEVELS


def test_v10_has_no_processes():
    res = build(calibrated(WORLDS["gulfstar"], BEHAVIOR_V10), seed=7, days=3)
    res.sim.run(until=res.end, plan_from=0.0)
    assert not res.sim.__dict__.get("process_log")
    assert not any((a.intent or "").startswith("proc_") for a in res.sim.acts.values())
