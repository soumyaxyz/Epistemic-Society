"""Multi-organization worlds: member builds composed into one valid scenario, pinned people, tie dials."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from simulator.scenario.builders.multi_world import build_multi, check_multi
from simulator.scenario.builders.org_world import load_brief
from simulator.scenario.validator import validate

ROOT = Path(__file__).resolve().parents[1]
BRIEF = ROOT / "simulator/scenario/briefs/academic_va_2026.json"


def _rel(spec, a, b):
    ent = {x["id"]: x for x in spec["agents"]}
    return next((r for r in ent[a].get("relationships", []) if r["to"] == b), None)


def test_academic_world_composes_and_validates():
    mb = load_brief(BRIEF)
    spec = build_multi(mb)
    assert validate(spec) == []
    people = spec["scenario"]["people"]
    assert set(people) == {"A", "B", "C", "D", "E"}
    orgs = {a["id"]: a["org"] for a in spec["agents"]}
    assert orgs[people["A"]] == orgs[people["B"]] == orgs[people["E"]] == "tidewater"
    assert orgs[people["C"]] == "blueridge" and orgs[people["D"]] == "jamesriver"
    ent = {a["id"]: a for a in spec["agents"]}
    assert ent[people["A"]]["manager"] == people["B"]
    assert ent[people["B"]]["role"] == "professor and lab director"
    assert "F-BUDGET-CAP" in ent[people["B"]]["knowledge"]
    r = _rel(spec, people["C"], people["D"])
    assert r["type"] == "collaborator" and r["weight"] == 0.2
    assert _rel(spec, people["D"], people["C"])["type"] == "collaborator"


def test_tie_weight_is_a_parameter():
    spec = build_multi(load_brief(BRIEF), tie_weights={"cd": 0.9})
    p = spec["scenario"]["people"]
    assert _rel(spec, p["C"], p["D"])["weight"] == 0.9
    with pytest.raises(ValueError):
        build_multi(load_brief(BRIEF), tie_weights={"nope": 0.5})


def test_check_multi_names_world_wide_conflicts():
    mb = copy.deepcopy(load_brief(BRIEF))
    mb["members"][1]["departments"]["tsu_cs"] = mb["members"][1]["departments"].pop("bru_cs")
    mb["members"][1]["people"]["C"]["department"] = "tsu_cs"
    mb["ties"].append({"id": "zz", "from": "A", "to": "Q", "type": "collaborator", "weight": 0.5})
    errs = "\n".join(check_multi(mb))
    assert "'tsu_cs' is used by" in errs and "'Q'" in errs
