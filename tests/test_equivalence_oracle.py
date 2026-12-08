"""Builder equivalence test tools: the structural comparison and the oracle replay."""

import json
from pathlib import Path

import pytest
import yaml

from simulator.scenario import equivalence as EQ
from simulator.scenario import oracle as OR
from simulator.scenario import scenario_builder as SB

ROOT = Path(__file__).resolve().parents[1]
BRIEFS = ROOT / "simulator/scenario/briefs"
SPECS = ROOT / "simulator/scenario/scenarios"


@pytest.mark.parametrize("w", ["academic_va_2026", "meridian_2001", "gulfstar_2026"])
def test_world_matches_itself(w):
    spec = yaml.safe_load((SPECS / f"{w}_staffed.yaml").read_text())
    res = EQ.compare(spec, spec)
    bad = [x["metric"] for x in res["metrics"] if x["match"] is False]
    # judged on the rebuilt side only: the stored worlds predate core_idea; Gulfstar maps Henry Hub to a topic
    # outside its taxonomy (energy_prices)
    allowed = {"core idea stored verbatim (rebuilt)", "conditions (file, series, topics)"}
    assert set(bad) <= allowed, bad


def test_noise_removes_seed_draws():
    spec = yaml.safe_load((SPECS / "academic_va_2026_staffed.yaml").read_text())
    other = json.loads(json.dumps(spec))
    other["claims"][0]["salience"] = 1.0
    plain = EQ.compare(spec, other)
    assert not next(x for x in plain["metrics"] if x["metric"].startswith("claims"))["match"]
    denoised = EQ.compare(spec, other, noise=other)
    assert next(x for x in denoised["metrics"] if x["metric"].startswith("claims"))["match"]


def test_nearest_level():
    assert OR.nearest(SB.LEVELS["network"], 1.5) == "medium"
    assert OR.nearest(SB.LEVELS["strength"], 0.6) == "medium"


def test_oracle_settings_carry_meridian_answers():
    s, losses = OR.oracle_settings(json.loads((BRIEFS / "meridian_2001.json").read_text()))
    assert [o["id"] for o in s["organizations"]] == ["meridian"]
    assert next(f for f in s["facts"] if f["id"] == "F-BUDGET")["leads_of"] == ["meridian"]
    assert s["setting"]["collection_lag_days"] == 252
    assert s["scripted"][0]["to"] == ["@lead(Credit)"]
    assert losses == []


def test_oracle_records_a_coarse_word():
    b = json.loads((BRIEFS / "gulfstar_2026.json").read_text())
    b["members"][0]["org"]["exposure"]["diaspora"] = 0.6
    _, losses = OR.oracle_settings(b)
    assert any("exposure diaspora 0.6" in x for x in losses)


def test_fix_member_renames_list_references():
    b = {"departments": {"traders": {"title": "Trading"}}, "lists": [{"id": "list_traders", "departments": []}],
         "broadcasters": [{"id": "wire", "to": ["list_traders"]}], "list_posters": {"list_traders": ["@lead(traders)"]}}
    o = {"id": "acme", "name": "Acme Energy", "n_tracked": 4}
    out = SB.fix_member(b, o, {"topics": []}, [])
    assert out["lists"][0]["id"] == "list_acme_traders"
    assert out["broadcasters"][0]["id"] == "acme_wire"
    assert out["broadcasters"][0]["to"] == ["list_acme_traders"]
    assert "list_acme_traders" in out["list_posters"]


def _settings(**extra):
    s = {"setting": {"place": "Houston, TX", "timezone": "America/Chicago", "start": "2001-08-06", "days": 30},
         "topics": ["credit", "market_data"], "organizations": [], "people": [], "ties": [], "facts": [], "events": []}
    s.update(extra)
    return s


def _member(oid="acme", depts=("credit", "risk")):
    return {"org": {"id": oid, "name": "Acme"}, "departments": {f"{oid}_{d}": {"title": d.title()} for d in depts}}


def test_composite_routes_member_items_and_keeps_new_slots():
    s = _settings(
        setting={"place": "Houston, TX", "timezone": "America/Chicago", "start": "2001-08-06", "days": 30,
                 "holidays": ["2001-09-03"], "collection_lag_days": 252, "calendars": {"budget": ["2001-08-31"]}},
        facts=[{"id": "F-A", "content": "x", "known_by": ["acme/Credit"], "leads_of": ["acme"], "protected": True,
                "category": "market"},
               {"id": "F-B", "content": "y", "known_by": ["acme"]}],
        events=[{"id": "ev-cp", "at": "2001-08-21T16:30", "scope": "nation", "content": "cut {org(@ext(counterparty,credit manager))}",
                 "promote": ["@ext(counterparty,credit manager)"]},
                {"id": "ev-storm", "at": "2001-08-27T05:00", "scope": "city", "content": "storm", "places": ["Houston", "Gulf"],
                 "exposure": {"energy": "high"}}],
        scripted=[{"at": "2001-08-22T09:00", "from": "@ext(counterparty,credit manager)", "to": ["@lead(Credit)"],
                   "act": "request", "noun": "a call", "due": "2001-08-23T17:00", "effort": 1}],
        outside_ties=[{"org": "acme", "from": "@ext(counterparty,credit manager)", "to": "@lead(Credit)", "type": "client",
                       "weight": 0.6}],
        fact_sharing={}, conditions=[{"path": "t.yaml", "topics": {"weather": ["power_trading"], "gas": ["credit"]}}],
        core_idea="another energy-trading firm")
    m = _member()
    cb = SB.composite("req", s, [m])
    assert cb["core_idea"] == "another energy-trading firm"
    assert cb["setting"]["holidays"] == ["2001-09-03"] and cb["setting"]["collection_lag_days"] == 252
    assert cb["calendars"] == {"budget": ["2001-08-31"]}
    assert cb["defaults"] == {"traits": {}}
    # held inside one organization (a department, its leads): the member's claim
    assert [c["id"] for c in m["claims"]] == ["F-A"] and m["claims"][0]["protected"] and m["claims"][0]["category"] == "market"
    assert m["knowledge"] == {"acme_credit": ["F-A"]} and m["lead_knowledge"] == ["F-A"]
    assert [c["id"] for c in cb["claims"]] == ["F-B"] and cb["knowledge"] == {"acme": ["F-B"]}
    # member references go to the member; world news stays in the world
    assert [e["id"] for e in m["timeline"]] == ["ev-cp"] and [e["id"] for e in cb["timeline"]] == ["ev-storm"]
    assert cb["timeline"][0]["places"] == ["Houston", "Gulf"] and cb["timeline"][0]["exposure"] == {"energy": 0.75}
    assert m["scripted"][0]["to"] == ["@lead(acme_credit)"] and m["scripted"][0]["task"]["due"] == "2001-08-23T17:00"
    assert m["extra_ties"][0]["weight"] == 0.6
    # a series feeds only taxonomy topics
    assert cb["timeline_files"][0]["topics"] == {"gas": ["credit"]}


def test_composite_multi_org_event():
    s = _settings(events=[{"id": "ev-h", "at": "2025-12-25T09:00", "scope": "org", "orgs": ["a", "b"], "content": "holiday"}])
    cb = SB.composite("req", s, [_member("a"), _member("b")])
    assert cb["timeline"][0]["orgs"] == ["a", "b"]


def test_person_numbers_win_over_words():
    o = {"id": "acme", "name": "Acme Energy", "n_tracked": 4}
    p = {"key": "A", "org": "acme", "role": "r", "network": "medium", "disclosure": "medium", "network_value": 1.5,
         "disclosure_value": 0.6, "concerns": {"credit": 0.9}}
    out = SB.fix_member({"departments": {"acme_credit": {"title": "Credit"}}}, o, {"topics": []}, [p])
    assert out["people"]["A"]["sociability"] == 1.5 and out["people"]["A"]["traits"]["disclosure"] == 0.6
    assert out["people"]["A"]["concerns"] == {"credit": 0.9}


@pytest.mark.parametrize("w,core", [
    ("meridian_2001", "another energy-trading firm around the time of the Enron crisis, as it evolves."),
    ("academic_va_2026", "academics in three institutes in Virginia — a research group and its collaborators"),
    ("gulfstar_2026", "three Houston hospitals during the Maduro crisis — not directly related, but affected for obvious reasons.")])
def test_oracle_replay_matches_structure(w, core):
    """The builder's deterministic steps carry every answer of the three worlds (static 4b metrics; N, M and
    processes need several seeds and trial builds and are run by hand)."""
    cb, spec, losses = OR.replay(json.loads((BRIEFS / f"{w}.json").read_text()), core)
    assert losses == []
    orig = yaml.safe_load((SPECS / f"{w}_staffed.yaml").read_text())
    res = EQ.compare(orig, spec)
    bad = {x["metric"] for x in res["metrics"] if x["match"] is False}
    # Gulfstar: the builder drops the Henry Hub -> energy_prices map (not a Gulfstar topic); Academia: the tie on
    # E's reporting line to B has a drawn weight (seed noise, removed with --noise in the full test)
    allowed = {"gulfstar_2026": {"conditions (file, series, topics)"},
               "academic_va_2026": {"core ties (from, to, type, weight)"}}.get(w, set())
    assert bad <= allowed, bad
    assert spec["scenario"]["core_idea"] == core
