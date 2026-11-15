"""Thread engagement (simulator/society/engagement.py): fitted on D_G-train; cascades possible, self-limiting."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from simulator.engine.life import BEHAVIOR_V11
from simulator.scenario.calibration import apply_calibration
from simulator.scenario.loader import build, load_spec
from simulator.society import engagement as EN

GUL = "simulator/scenario/scenarios/gulfstar_2026_staffed.yaml"


@pytest.fixture(scope="module")
def run():
    spec = load_spec(GUL)
    spec["calibration"] = {**(spec.get("calibration") or {}), "profile": "enron_v6", "archetypes": "sampled"}
    spec["generation"] = {**(spec.get("generation") or {}), "behavior": sorted(BEHAVIOR_V11), "seed": 1000}
    res = build(apply_calibration(spec), seed=3, days=14)
    res.sim.run(until=res.end, plan_from=0.0)
    return res


def test_fitted_on_the_training_split_only():
    p = EN.params()
    assert p["split"].startswith("G-train")
    assert p["reply"]["coef"]["log_rec"] < 0 and p["reply_all"]["coef"]["log_rec"] < 0
    assert p["reply"]["coef"]["participated"] > 0


def test_reply_all_falls_with_the_audience(run):
    sim = run.sim
    lid = next(iter(sim.lists))
    small = SimpleNamespace(to=("a", "b"), cc=(), in_reply_to=None, act_id="x1")
    big = SimpleNamespace(to=(lid,), cc=(), in_reply_to=None, act_id="x2")
    assert EN.audience(sim, big) == len(sim.lists[lid]) or len(sim.lists[lid]) == 0
    if len(sim.lists[lid]) > 3:
        assert EN.p_reply_all(sim, big, "z", 0.2) < EN.p_reply_all(sim, small, "z", 0.2)


def test_list_mail_can_be_answered(run):
    sim = run.sim
    replied = [a for a in sim.acts.values() if a.in_reply_to and (p := sim.acts.get(a.in_reply_to)) is not None
               and any(r in sim.lists for r in (*p.to, *p.cc)) and (a.intent or "") in ("reply", "continue")]
    assert replied, "no ordinary reply to any list mail"


def test_storm_protection_only_from_2020(run):
    sim = run.sim
    old = getattr(sim, "era_year", None)
    try:
        sim.era_year = 2001
        a = SimpleNamespace(to=("a",), cc=(), in_reply_to=None, act_id="r")
        assert not EN.storm_blocked(sim, a)
    finally:
        sim.era_year = old


def test_participation_raises_continuation(run):
    sim = run.sim
    a = next(x for x in sim.acts.values() if x.in_reply_to and x.channel == "email")
    r = EN.root(sim, a)
    who = a.to[0]
    part = sim.__dict__.setdefault("_eng_part", set())
    had = (who, r) in part
    part.discard((who, r))
    p0 = EN.p_continue(sim, a, who, 0.3)
    part.add((who, r))
    p1 = EN.p_continue(sim, a, who, 0.3)
    if not had:
        part.discard((who, r))
    assert p1 > p0


def test_no_unsupported_assertions_with_cascades_allowed(run):
    assert run.sim.uar_report()["unsupported"] == 0
