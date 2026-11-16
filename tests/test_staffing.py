"""Staffing model (simulator/institutions/staffing.py): every member of a modeled organization holds a position."""
from __future__ import annotations

import copy

import pytest

from simulator.institutions import engine as E
from simulator.institutions import rebuild as RB
from simulator.institutions import staffing as ST
from simulator.scenario import org_archetypes as OA
from simulator.scenario.schema import all_agent_entries
from simulator.scenario.validator import validate


@pytest.fixture(scope="module", params=RB.WORLDS)
def built(request):
    raw, _ = RB.build(request.param)
    staffed = ST.staff(copy.deepcopy(raw), seed=0)
    return request.param, raw, staffed


def members(spec):
    orgs = {o["id"]: o for o in spec["organizations"]}
    out = []
    for a, g in all_agent_entries(spec):
        o = orgs.get(a.get("org"))
        if o is not None and a.get("department") and E.load_config(OA.archetype_of(o)):
            out.append((a, o))
    return out


def test_staffed_world_validates(built):
    assert validate(built[2]) == []


def test_every_member_has_a_position_and_a_job_title(built):
    for a, _ in members(built[2]):
        assert a.get("position") and a["position"] != "unassigned", (a["id"], a.get("role"))
        assert not ST.RELATIONAL.match((a.get("role") or "").lower()), a["role"]


def test_named_people_keep_their_titles(built):
    _, raw, staffed = built
    before = {a["id"]: a.get("role") for a, _ in all_agent_entries(raw)}
    for a, _ in all_agent_entries(staffed):
        if a.get("tracked") or not ST.RELATIONAL.match((before.get(a["id"]) or "").lower()):
            assert a.get("role") == before[a["id"]]


def test_the_relation_is_kept(built):
    _, raw, staffed = built
    before = {a["id"]: a.get("role") for a, _ in all_agent_entries(raw)}
    for a, _ in all_agent_entries(staffed):
        if ST.RELATIONAL.match((before.get(a["id"]) or "").lower()):
            assert a.get("cast_role")


def test_department_composition_follows_the_table(built):
    staffed = built[2]
    for oid, ds in staffed["staffing"]["organizations"].items():
        o = next(x for x in staffed["organizations"] if x["id"] == oid)
        cfg = E.load_config(OA.archetype_of(o))
        tot_free = {}
        for d, v in ds.items():
            shares = cfg["staffing"].get(v["type"] or "", {})
            if not shares or v["size"] < 20:
                continue
            s = sum(shares.values())
            top = max(shares, key=shares.get)
            # the largest position of the table is the largest in every sizeable department
            assert max(v["positions"], key=v["positions"].get) == top or \
                v["positions"].get(top, 0) >= 0.5 * v["size"] * shares[top] / s, (oid, d, v)
            tot_free[d] = v


def test_reporting_lines_follow_the_configuration(built):
    staffed = built[2]
    by_id = {a["id"]: a for a, _ in all_agent_entries(staffed)}
    for a, o in members(staffed):
        sup = (E.load_config(OA.archetype_of(o)).get("reports_to") or {}).get(a.get("position"))
        if sup and not a.get("tracked") and a.get("cast_role"):
            m = by_id.get(a.get("manager"))
            if m is not None and m.get("department") == a.get("department") and m.get("position") in sup:
                continue
            # no supervisor of that position in the department: the builder's manager stays
            assert not any(x.get("position") in sup and x["id"] != a["id"] for x, _ in members(staffed)
                           if x.get("department") == a.get("department") and x.get("org") == a.get("org"))


def test_staffing_is_deterministic(built):
    w, raw, staffed = built
    again = ST.staff(copy.deepcopy(raw), seed=0)
    assert again == staffed
