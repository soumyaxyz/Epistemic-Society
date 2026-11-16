"""Staffing is part of world building: the builder CLIs staff the world by default (`--staffing on|off`)."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from simulator.institutions import engine as E
from simulator.institutions import rebuild as RB
from simulator.scenario import org_archetypes as OA
from simulator.scenario.builders import meridian_2001 as MER
from simulator.scenario.builders import multi_world as MW
from simulator.scenario.schema import all_agent_entries
from simulator.scenario.validator import validate

ROOT = Path(__file__).resolve().parents[1]
SCEN = ROOT / "simulator/scenario/scenarios"
BRIEF = ROOT / "simulator/scenario/briefs/gulfstar_2026.json"


def body(path: Path) -> str:
    return "".join(x for x in path.read_text().splitlines(keepends=True) if not x.startswith("#"))


def members(spec):
    orgs = {o["id"]: o for o in spec["organizations"]}
    return [a for a, g in all_agent_entries(spec)
            if a.get("department") and a.get("org") in orgs and E.load_config(OA.archetype_of(orgs[a["org"]]))
            and (g or {}).get("kind") not in ("list", "automated") and a.get("kind") not in ("list", "automated")]


@pytest.fixture(scope="module")
def gulfstar(tmp_path_factory):
    d = tmp_path_factory.mktemp("gulfstar")
    MW.main([str(BRIEF), "--out", str(d / "on.yaml")])
    MW.main([str(BRIEF), "--out", str(d / "off.yaml"), "--staffing", "off"])
    return d / "on.yaml", d / "off.yaml"


def test_built_world_is_staffed_and_validates(gulfstar):
    spec = yaml.safe_load(gulfstar[0].read_text())
    assert validate(spec) == []
    ms = members(spec)
    assert ms and all(a.get("position") and a["position"] != "unassigned" for a in ms)
    assert spec["staffing"]["seed"] == 0
    head = gulfstar[0].read_text().splitlines()[:2]
    assert head[0].endswith("--staffing on") and head[1].startswith("# Staffing on (seed 0)")


def test_staffing_off_gives_the_unstaffed_world(gulfstar):
    spec = yaml.safe_load(gulfstar[1].read_text())
    assert "staffing" not in spec
    assert not any("position" in a for a, _ in all_agent_entries(spec))
    # the committed v10 baseline (its header line was written by the scenario builder's --restructure)
    assert gulfstar[1].read_text().split("\n", 1)[1] == (SCEN / "gulfstar_2026.yaml").read_text().split("\n", 1)[1]


def test_staffing_on_equals_rebuild(gulfstar):
    spec, _ = RB.build("gulfstar_2026", staffing_seed=0)
    assert yaml.safe_load(gulfstar[0].read_text()) == spec
    assert body(gulfstar[0]) == body(SCEN / "gulfstar_2026_staffed.yaml")


def test_staffing_seed_is_the_staffing_seed():
    raw, _ = RB.build("academic_va_2026")
    a = RB.build("academic_va_2026", staffing_seed=1)[0]
    from simulator.institutions.staffing import staff
    assert a == staff(copy.deepcopy(raw), 1) and a["staffing"]["seed"] == 1


def test_meridian_builder_staffs_by_default(tmp_path):
    out = tmp_path / "m.yaml"
    MER.main(["--out", str(out)])
    assert body(out) == body(SCEN / "meridian_2001_staffed.yaml")
    off = tmp_path / "off.yaml"
    MER.main(["--out", str(off), "--staffing", "off"])
    assert off.read_text() == (SCEN / "meridian_2001.yaml").read_text()


def test_configurator_and_scenario_builder_staff_the_final_world(tmp_path):
    from simulator.scenario import configurator as CF
    from simulator.scenario import scenario_builder as SB
    from simulator.scenario.builders.org_world import load_brief
    b = load_brief(ROOT / "simulator/scenario/briefs/meridian_2001.json")
    b["scale"] = {**(b.get("scale") or {}), "k": 24, "internal_per_dept": 10}
    spec, errs = CF.try_build(copy.deepcopy(b), staffing_seed=0)
    assert errs == [] and all(a["position"] != "unassigned" for a in members(spec))
    raw, errs = CF.try_build(copy.deepcopy(b))
    assert errs == [] and "staffing" not in raw
    cb = load_brief(BRIEF)
    spec, errs = SB.try_compose(cb)  # the composite is staffed by default
    assert errs == [] and spec["staffing"]["seed"] == 0 and spec == RB.build("gulfstar_2026", staffing_seed=0)[0]
