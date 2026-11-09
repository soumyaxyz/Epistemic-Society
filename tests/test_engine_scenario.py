"""M4: YAML scenario schema, loader, validator, and the two shipped scenarios."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from simulator.scenario.loader import build, load, load_spec
from simulator.scenario.validator import ScenarioError, validate

SCEN = Path(__file__).resolve().parents[1] / "simulator/scenario/scenarios"
DMV, OIL = SCEN / "dmv.yaml", SCEN / "houston_oil_2025.yaml"


def test_shipped_scenarios_validate():
    assert validate(load_spec(DMV)) == []
    assert validate(load_spec(OIL)) == []


def test_oil_scenario_population_shape():
    res = load(OIL, days=0)
    assert sorted(res.tracked) == ["jenna_cole", "luis_herrera", "maria_delgado", "priya_nair", "tom_becker"]
    outside = sum(len(v) for v in res.groups.values())
    assert outside == 25 and set(res.groups) == {"M1", "M2", "M3", "M4", "M5", "M6"}
    assert set(res.automated) == {"market_alerts", "hr_notices"}
    sim = res.sim
    # profiles carry relationships with per-category relevance, auto-filled from org structure
    maria = sim.profiles["maria_delgado"]
    assert maria.relationships["sam_okafor"].type == "manager"
    assert sim.profiles["sam_okafor"].relationships["maria_delgado"].type == "report"
    assert maria.relevance("david_delgado", "crisis") > maria.relevance("nina_patel", "crisis")
    # personal facts are world claims known to their owner, with protected labels
    c = sim.world.claims["P-LUIS-MOM"]
    assert c.kind == "personal" and c.protected == "family_location" and c.origin_agent == "luis_herrera"
    assert sim.ledger.knows("luis_herrera", "P-LUIS-MOM", 0) and not sim.ledger.knows("maria_delgado", "P-LUIS-MOM", 0)
    assert res.priors_used["ana_herrera"]  # defaults are labelled as author priors


@pytest.mark.parametrize("mutate,needle", [
    (lambda s: s["agents"][0]["relationships"].append({"to": "nobody"}), "unknown agent 'nobody'"),
    (lambda s: s["timeline"].append({"id": "late", "at": "2026-01-01T00:00", "claims": []}), "outside the horizon"),
    (lambda s: s["agents"][0].update(concerns={"astrology": 0.5}), "not in taxonomy.topics"),
    (lambda s: s["agents"][0].update(knowledge=["F-NOPE"]), "unknown claim 'F-NOPE'"),
    (lambda s: s["scripted"].append({"at": "2025-01-10T09:00", "from": "ghost", "to": ["priya_nair"]}), "unknown sender"),
    (lambda s: s["timeline"][0].update(severity=3), "severity must be in [0,1]"),
    (lambda s: [a.update(tracked=False) for a in s["agents"]], "no tracked agents"),
])
def test_validator_catches_broken_references(mutate, needle):
    spec = copy.deepcopy(load_spec(OIL))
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


def test_oil_scenario_runs_a_week_with_zero_unsupported_assertions():
    res = load(OIL, days=7, seed=2)
    sim = res.sim
    sim.run(until=res.end)
    sim.finalize()
    assert len(sim.messages) > 200
    assert sim.uar_report()["unsupported"] == 0
    channels = {a.channel for a in sim.acts.values()}
    assert {"email", "meeting", "chat"} <= channels
    assert sim.channels["meeting"].meetings
    news = [r for r in sim.ledger.records("maria_delgado") if r.channel == "news"]
    assert news  # the crude price story reached the trader
