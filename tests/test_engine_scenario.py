"""M4: YAML scenario schema, loader, validator, and the two shipped scenarios."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from simulator.scenario.loader import build, load, load_spec
from simulator.scenario.validator import ScenarioError, validate

SCEN = Path(__file__).resolve().parents[1] / "simulator/scenario/scenarios"
FIX = Path(__file__).resolve().parent / "fixtures"
DMV, GULF = FIX / "dmv.yaml", SCEN / "gulfstar_2026_staffed.yaml"


def test_shipped_scenarios_validate():
    assert validate(load_spec(DMV)) == []
    assert validate(load_spec(GULF)) == []


def test_gulfstar_population_shape():
    res = load(GULF, days=0)
    assert len(res.tracked) == 50
    orgs = {o["id"] for o in res.spec["organizations"]} if hasattr(res, "spec") else None
    sim = res.sim
    if orgs is not None:
        assert {"bayou", "westbury", "clinton"} <= orgs
    # relationships are reciprocal along reporting lines, auto-filled from org structure
    pairs = [(a, b) for a, p in sim.profiles.items() for b, r in p.relationships.items() if r.type == "manager"]
    assert pairs
    a, b = pairs[0]
    assert sim.profiles[b].relationships[a].type == "report"
    assert res.priors_used  # defaults are labelled as author priors


@pytest.mark.parametrize("mutate,needle", [
    (lambda s: s["agents"][0]["relationships"].append({"to": "nobody"}), "unknown agent 'nobody'"),
    (lambda s: s["timeline"].append({"id": "late", "at": "2027-01-01T00:00", "claims": []}), "outside the horizon"),
    (lambda s: s["agents"][0].update(concerns={"astrology": 0.5}), "not in taxonomy.topics"),
    (lambda s: s["agents"][0].update(knowledge=["F-NOPE"]), "unknown claim 'F-NOPE'"),
    (lambda s: s["scripted"].append({"at": "2025-01-10T09:00", "from": "ghost", "to": ["priya_nair"]}), "unknown sender"),
    (lambda s: s["timeline"][0].update(severity=3), "severity must be in [0,1]"),
    (lambda s: [a.update(tracked=False) for a in s["agents"]], "no tracked agents"),
])
def test_validator_catches_broken_references(mutate, needle):
    spec = copy.deepcopy(load_spec(GULF))
    mutate(spec)
    errs = validate(spec)
    assert any(needle in e for e in errs), errs
    with pytest.raises(ScenarioError):
        build(spec)


def test_dmv_port_keeps_institutional_gating():
    res = load(DMV)
    sim = res.sim
    sim.run(until=res.end)
    sim.finalize()
    end = res.end
    # org-scoped outage: DMV staff only
    assert sim.ledger.knows("clerk_alice", "F-OUTAGE", end)
    assert not sim.ledger.knows("resident_carol", "F-OUTAGE", end) or \
        sim.ledger.provenance("resident_carol", "F-OUTAGE").mode == "testimony"
    # the renewal reaches the notifier by record access, and Carol only through its email
    assert sim.ledger.provenance("dmv_auto_notify", "F-RENEWAL").mode == "record_access"
    notices = [m for m in sim.messages.values() if m.sender == "dmv_auto_notify"]
    assert notices and notices[0].to == ("resident_carol",)
    rec = sim.ledger.provenance("resident_carol", "F-RENEWAL")
    if rec is not None:
        assert rec.channel == "email" and rec.source_agent in ("dmv_auto_notify", "clerk_alice", "clerk_bob")
    assert sim.uar_report()["unsupported"] == 0


def test_gulfstar_runs_a_week_with_zero_unsupported_assertions():
    res = load(GULF, days=7, seed=2)
    sim = res.sim
    sim.run(until=res.end)
    sim.finalize()
    assert len(sim.messages) > 200
    assert sim.uar_report()["unsupported"] == 0
    channels = {a.channel for a in sim.acts.values()}
    assert {"email", "meeting"} <= channels
    assert sim.channels["meeting"].meetings
    news = [r for a in res.tracked for r in sim.ledger.records(a) if r.channel == "news"]
    assert news  # the outside events reached tracked people through the news
