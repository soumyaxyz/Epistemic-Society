"""Generic organization-world builder: brief checks and the meridian_2001 regression."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from simulator.scenario.builders.org_world import build_world, check_brief, load_brief
from simulator.scenario.validator import validate

ROOT = Path(__file__).resolve().parents[1]
BRIEF = ROOT / "simulator/scenario/briefs/meridian_2001.json"


def test_meridian_brief_reproduces_the_committed_scenario():
    from simulator.institutions.staffing import staff
    spec = staff(build_world(load_brief(BRIEF)), 0)
    committed = yaml.safe_load((ROOT / "simulator/scenario/scenarios/meridian_2001_staffed.yaml").read_text())
    assert spec == committed


def test_small_world_from_the_meridian_brief_validates():
    b = load_brief(BRIEF)
    assert check_brief(b) == []
    spec = build_world(b, k=24, internal_per_dept=10)
    assert validate(spec) == []
    assert len(spec["agents"]) == 24


def test_check_brief_names_the_problems():
    b = copy.deepcopy(load_brief(BRIEF))
    b["departments"]["risk"]["concerns"]["astrology"] = 0.5
    b["knowledge"]["risk"].append("F-NOPE")
    b["timeline"][0]["scope"] = "galaxy"
    b["broadcasters"][3]["to"].append("@tracked(nowhere)")
    errs = "\n".join(check_brief(b))
    for s in ("astrology", "F-NOPE", "galaxy", "@tracked(nowhere)"):
        assert s in errs
