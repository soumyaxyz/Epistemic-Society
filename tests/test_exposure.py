import copy
import json
from pathlib import Path

import pytest
import yaml

from simulator.agents.profile import AgentProfile
from simulator.engine import priority as P
from simulator.scenario.validator import validate
from simulator.society import exposure as X

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests/fixtures"
REG = yaml.safe_load((ROOT / "docs/evidence/parameters.yaml").read_text())["engine_v14"]


def test_closeness_is_max_over_channels_of_intensity_times_sensitivity():
    ev = {"exposure": {"diaspora": 1.0, "energy": 0.5}}
    assert X.closeness(ev, {"diaspora": 0.75, "energy": 0.5}) == 0.75
    assert X.closeness(ev, {"energy": 0.5}) == 0.25
    assert X.closeness(ev, {"supply": 1.0}) == 0.0
    assert X.closeness({}, {"diaspora": 1.0}) == 0.0
    assert X.closeness(ev, None) == 0.0


def test_priority_closeness_takes_exposure_as_one_more_term():
    prof = AgentProfile("a", city="Houston")
    ev = {"severity": 0.9, "scope": "world", "places": ["Venezuela"], "topics": []}
    base = P.closeness(ev, prof)
    assert base == P.PRIORS["scope_closeness"]["world"]
    assert P.closeness(ev, prof, exposure=0.0) == base  # default: unchanged
    assert P.closeness(ev, prof, exposure=0.1) == base  # below scope: the max keeps scope
    assert P.closeness(ev, prof, exposure=0.75) == 0.75
    assert P.impact(ev, prof, exposure=0.75) == pytest.approx(0.9 * 0.75)


def test_of_member_reads_the_loaders_org_table():
    class Sim:
        org_exposure = {"h": {"diaspora": 0.5}}
    ev = {"exposure": {"diaspora": 1.0}}
    assert X.of_member(Sim, "h", ev) == 0.5
    assert X.of_member(Sim, "other", ev) == 0.0
    assert X.of_member(Sim, None, ev) == 0.0
    assert X.of_member(object(), "h", ev) == 0.0  # a sim without declarations


def _dmv():
    return yaml.safe_load((FIX / "dmv.yaml").read_text())


def test_validator_checks_channels_and_range():
    spec = _dmv()
    assert validate(spec) == []
    spec["organizations"][0]["exposure"] = {"diaspora": 0.5}
    spec["timeline"][0]["exposure"] = {"attention": 1.0}
    assert validate(spec) == []
    bad = copy.deepcopy(spec)
    bad["organizations"][0]["exposure"] = {"weather": 0.5}
    bad["timeline"][0]["exposure"] = {"energy": 1.5}
    errs = validate(bad)
    assert any("unknown exposure channel 'weather'" in e for e in errs)
    assert any("exposure[energy] must be in [0,1]" in e for e in errs)


def _impacts(spec, fact):
    from simulator.scenario.loader import build
    res = build(spec, seed=3, days=3)
    res.sim.run(until=res.end, plan_from=0.0)
    return {a: [i["impact"] for i in rt.impacts if i["claim"] == fact]
            for a, rt in res.sim.runtimes.items() if getattr(rt, "impacts", None)}


def test_exposure_raises_impact_of_a_distant_event_in_a_run():
    spec = _dmv()
    ev = spec["timeline"][0]  # a nation-scope news event (closeness 0.35 by scope)
    fact = ev["claims"][0]["id"]
    before = _impacts(copy.deepcopy(spec), fact)
    spec["organizations"][0]["exposure"] = {"supply": 1.0}
    ev["exposure"] = {"supply": 1.0}
    after = _impacts(spec, fact)
    sev = float(ev["severity"])
    org = {a["id"] for a in spec["agents"] if a.get("org") == "dmv"}
    for a, v in after.items():
        if not v:
            continue
        if a in org:  # members take the event at full closeness through the supply channel
            assert max(v) == pytest.approx(sev), (a, v, before.get(a))
        else:  # outside the organization nothing changes
            assert v == before.get(a), (a, v, before.get(a))
    assert any(max(before[a] or [1.0]) < sev for a in org if a in before)


def test_worlds_without_declarations_are_unchanged_by_the_mechanism():
    spec = _dmv()
    fact = spec["timeline"][0]["claims"][0]["id"]
    a = _impacts(copy.deepcopy(spec), fact)
    spec["organizations"][0]["exposure"] = {"supply": 1.0}  # an org profile alone moves nothing
    b = _impacts(spec, fact)
    assert a == b


def _brief_exposures():
    for p in sorted((ROOT / "simulator/scenario/briefs").glob("*.json")):
        b = json.loads(p.read_text())
        for m in b.get("members") or []:
            for c, v in ((m.get("org") or {}).get("exposure") or {}).items():
                yield p.stem, "orgs", c, v
        for e in b.get("timeline") or []:
            for c, v in (e.get("exposure") or {}).items():
                yield p.stem, "events", c, v


def test_brief_exposures_are_on_the_rubric_and_registered():
    rows = list(_brief_exposures())
    assert rows, "no exposure declarations in any brief"
    levels = set(X.LEVELS.values())
    for world, kind, c, v in rows:
        assert c in X.CHANNELS, (world, c)
        assert v in levels, f"{world} {kind} {c}={v}: not on the LEVELS rubric"
        key = f"exposure.{world.split('_')[0]}_{kind}"
        assert key in REG and REG[key]["class"] in ("A", "B", "E3"), f"{key} not registered in parameters.yaml"
    for k in ("exposure.mechanism", "exposure.levels"):
        assert k in REG


def test_gulfstar_build_carries_exposure_to_the_spec():
    from simulator.scenario.builders.multi_world import build_multi
    from simulator.scenario.builders.org_world import load_brief
    spec = build_multi(load_brief(ROOT / "simulator/scenario/briefs/gulfstar_2026.json"), 0)
    orgs = {o["id"]: o for o in spec["organizations"]}
    assert {"bayou", "westbury", "clinton"} <= {k for k, o in orgs.items() if o.get("exposure")}
    strike = next(e for e in spec["timeline"] if e["id"] == "ev-maduro-strike")
    assert strike["exposure"]["diaspora"] == 1.0
    assert validate(spec) == []
