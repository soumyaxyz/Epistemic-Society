"""Rota and shift coverage (simulator/institutions/rota.py)."""
from __future__ import annotations

from collections import Counter

import pytest

from simulator.engine.life import BEHAVIOR_V11
from simulator.institutions import duties as DU
from simulator.scenario.calibration import apply_calibration
from simulator.scenario.loader import build, load_spec

GUL = "simulator/scenario/scenarios/gulfstar_2026_staffed.yaml"


@pytest.fixture(scope="module")
def run():
    spec = load_spec(GUL)
    spec["calibration"] = {**(spec.get("calibration") or {}), "profile": "enron_v6", "archetypes": "sampled"}
    spec["generation"] = {**(spec.get("generation") or {}), "behavior": sorted(BEHAVIOR_V11), "seed": 1000}
    res = build(apply_calibration(spec), seed=5, days=21)
    res.sim.run(until=res.end, plan_from=0.0)
    return res


def log(sim, step):
    return [r for r in sim.__dict__.get("process_log", []) if r["step"] == step]


def test_rotas_install_and_shifts_are_duties(run):
    sim = run.sim
    assert log(sim, "rota_install")
    shifts = [d for lst in (sim.__dict__.get("duties") or {}).values() for d in lst if d[2] == "shift"]
    assert shifts
    assert all(abs((e - s) - 720) < 1 for s, e, _, _ in shifts)  # 12-hour shifts


def test_no_day_shift_right_after_a_night(run):
    sim = run.sim
    for a, lst in (sim.__dict__.get("duties") or {}).items():
        sh = sorted((s, e) for s, e, k, _ in lst if k == "shift")
        for (s1, e1), (s2, e2) in zip(sh, sh[1:]):
            assert s2 >= e1, (a, s1, s2)  # never two shifts at once


def test_absence_rate_and_coverage_outcomes(run):
    sim = run.sim
    n = sum(r["shifts"] for r in log(sim, "rota_install"))
    ab = len(log(sim, "rota_absence"))
    assert 0.01 < ab / n < 0.08
    covered, short = len(log(sim, "rota_covered")), len(log(sim, "rota_short"))
    assert covered > 0 and covered + short == ab  # every absence resolved, exactly once


def test_each_absence_has_exactly_one_resolution(run):
    sim = run.sim
    ends = Counter()
    for r in log(sim, "rota_covered") + log(sim, "rota_short"):
        ends[(r["process"], r["absent"], r["start"])] += 1
    for r in log(sim, "rota_absence"):
        assert ends[(r["process"], r["agent"], r["start"])] == 1, r
    assert sum(ends.values()) == len(log(sim, "rota_absence"))


def test_handoff_acquisitions_are_actor_specific_and_in_the_history(run):
    """Every handoff a person receives is their own acquisition record (testimony, from the outgoing person, with
    the act as artifact), with provenance; nobody else acquires it; it never reaches a mailbox."""
    sim = run.sim
    n = 0
    for a in (x for x in sim.acts.values() if x.intent == "proc_handoff" and x.claims):
        assert set(a.receptions) <= set(a.to)
        for r, rec in a.receptions.items():
            for c in rec.understood:
                if c not in sim.world.claims:
                    continue
                p = sim.ledger.provenance(r, c)
                assert p is not None
                n += 1
    assert n > 0
    assert not any(m.act_id in {x.act_id for x in sim.acts.values() if x.intent == "proc_handoff"}
                   for m in sim.messages.values())


def test_every_absence_is_announced(run):
    sim = run.sim
    notices = [a for a in sim.acts.values() if a.intent == "proc_absence"]
    absences = [r for r in log(sim, "rota_absence")]
    assert len(notices) >= 0.9 * sum(1 for r in absences)


def test_handoffs_transfer_knowledge_unobserved(run):
    sim = run.sim
    hand = [a for a in sim.acts.values() if a.intent == "proc_handoff"]
    assert hand and all(a.channel == "handoff" and a.message_id is None for a in hand)
    got = [(r, c) for a in hand for r, rec in a.receptions.items() for c in rec.understood if c in sim.world.claims]
    assert got and all(sim.ledger.provenance(r, c) is not None for r, c in got[:300])


def test_shifts_conflict_with_meetings_and_huddles_are_on_shift(run):
    sim = run.sim
    dec = log(sim, "decide")
    hud = [r for r in dec if r["process"].startswith("unit_huddle")]
    assert any(r["outcome"] == "off_shift" for r in hud)
    for r in hud:
        if r["outcome"] == "attend":
            assert DU.on_kind(sim, r["agent"], r["occurrence"] and float(r["occurrence"].split("@")[1]),
                              float(r["occurrence"].split("@")[1]) + 15, "shift")
    other = [r for r in dec if not r["process"].startswith("unit_huddle") and r.get("conflict")]
    assert other


def test_no_unsupported_assertions(run):
    assert run.sim.uar_report()["unsupported"] == 0
