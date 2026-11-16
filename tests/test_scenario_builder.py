"""Scenario builder: plan -> interview -> settings -> per-organization drafts -> one composed world (fake LLM)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from simulator.scenario import scenario_builder as SB
from simulator.scenario.builders.org_world import load_brief

ROOT = Path(__file__).resolve().parents[1]
ACADEMIC = load_brief(ROOT / "simulator/scenario/briefs/academic_va_2026.json")

PLAN = {"theme": "three universities", "place": None, "timezone": None, "start": None, "days": None, "total_tracked": 15,
        "organizations": [{"id": "tidewater", "name": "Tidewater State University", "kind": "university", "n_tracked": None},
                          {"id": "blueridge", "name": "Blue Ridge University", "kind": "university", "n_tracked": None},
                          {"id": "jamesriver", "name": "James River College", "kind": "university", "n_tracked": None}],
        "people": [{"key": k, "org": o} for k, o in (("A", "tidewater"), ("B", "tidewater"), ("E", "tidewater"),
                                                     ("C", "blueridge"), ("D", "jamesriver"))],
        "extra_questions": ["Is there a shared grant?"]}

SETTINGS = {
    "setting": {"place": "Virginia", "timezone": "America/New_York", "start": "2026-02-02", "days": 21},
    "topics": ["research", "publications", "funding", "data", "students", "computing", "teaching", "grants_admin"],
    "organizations": [
        {"id": "tidewater", "name": "Tidewater State University", "kind": "university", "n_tracked": 5,
         "departments": ["Computer Science"], "untracked_per_department": 12, "insularity": "low", "outward": "high"},
        {"id": "blueridge", "name": "Blue Ridge University", "kind": "university", "n_tracked": 5,
         "departments": ["Computer Science"], "untracked_per_department": 15, "insularity": "high", "network_spread": "high"},
        {"id": "jamesriver", "name": "James River College", "kind": "university", "n_tracked": 5,
         "departments": ["Information Science"], "disclosure": "high"}],
    "people": [
        {"key": "A", "org": "tidewater", "department": "Computer Science", "role": "research scientist", "network": "medium",
         "disclosure": "medium", "reports_to": "B"},
        {"key": "B", "org": "tidewater", "role": "professor and lab director", "network": "wide", "disclosure": "high"},
        {"key": "E", "org": "tidewater", "role": "junior researcher", "network": "small", "reports_to": "A"},
        {"key": "C", "org": "blueridge", "role": "professor", "network": "wide"},
        {"key": "D", "org": "jamesriver", "role": "professor", "network": "wide"}],
    "ties": [{"from": "A", "to": "B", "strength": "strong"}, {"from": "A", "to": "C", "strength": "medium", "type": "collaborator"},
             {"from": "C", "to": "D", "strength": "weak", "type": "collaborator"}, {"from": "D", "to": "C", "strength": "weak"}],
    "facts": [{"id": "F-PROPOSAL-DUE", "content": "The joint proposal is due on February 20", "topics": ["funding"],
               "known_by": ["B", "C"]},
              {"id": "budget cap", "content": "The budget is capped at one million dollars", "known_by": ["tidewater"]}],
    "events": [{"id": "page-limit", "at": "2026-02-09T10:00", "scope": "nation", "content": "The agency cuts the page limit"},
               {"id": "ev-reviews", "at": "2026-02-12T14:00", "scope": "personal", "people": ["A", "E"],
                "content": "Reviews for the workshop paper are in", "category": "academic"},
               {"id": "ev-snow", "at": "2026-02-16T06:00", "scope": "org", "org": "tidewater", "content": "Campus closes for snow"}],
}


def member_draft(name: str) -> dict:
    """What the single-organization configurator might return: its own (colliding) ids, no people."""
    src = next(m for m in ACADEMIC["members"] if m["name"] == name)
    b = copy.deepcopy(src)
    b.pop("people", None)
    d0 = next(iter(b["departments"]))
    b["departments"] = {"cs": b["departments"][d0]}
    b["report_to_top"] = ["cs"]
    b["all_list"] = {"id": "list_all", "name": "everyone"}
    b["broadcasters"] = [{"id": "news", "name": "Research news", "to": ["list_all"], "days": "Mon", "hour": 9,
                          "content": "News no. {n} ({date})", "topics": ["research"], "category": "routine"}]
    b["claims"] = [{"id": "F-LOCAL", "content": "A local fact", "topics": ["research"]}]
    b["knowledge"] = {"cs": ["F-LOCAL"]}
    b["timeline"] = []
    b["setting"] = {"place": "Virginia", "timezone": "America/New_York", "start": "2026-02-02", "days": 21,
                    "domain": "x.example"}
    b["topics"] = list(ACADEMIC["topics"])
    return b


def fake_chat(calls):
    def chat_fn(url, model, messages, **kw):
        sys_, user = messages[0]["content"], messages[-1]["content"]
        calls.append(sys_[:20])
        if sys_.startswith("TASK: plan"):
            out = PLAN
        elif sys_.startswith("TASK: settings"):
            out = SETTINGS
        else:
            name = next(m["name"] for m in ACADEMIC["members"] if m["name"] in user)
            out = member_draft(name)
        return json.dumps(out)
    return chat_fn


def test_questions_follow_the_plan():
    plan = copy.deepcopy(PLAN)
    sb = SB.ScenarioBuilder("u", "m", chat_fn=fake_chat([]))
    plan = sb.plan("five people at each of three universities")
    assert [o["n_tracked"] for o in plan["organizations"]] == [5, 5, 5]
    ids = [q["id"] for q in SB.questions(plan)]
    for want in ("setting", "story", "facts", "org.tidewater.background", "org.blueridge.insularity",
                 "org.tidewater.group", "person.A", "person.D", "ties", "extra.0"):
        assert want in ids, want
    assert all(q["default"] for q in SB.questions(plan))
    many = {**plan, "people": [{"key": f"P{i}", "org": "tidewater"} for i in range(40)]}
    ids = [q["id"] for q in SB.questions(many)]
    assert "people.general" in ids and not any(i.startswith("person.") for i in ids)
    none = {**plan, "people": []}
    ids = [q["id"] for q in SB.questions(none)]
    assert "people.any" in ids and "ties" not in ids


def test_interview_answers_and_defaults():
    qs = SB.questions(PLAN)
    t = SB.interview(qs, {"setting": "Virginia, Feb 2026, three weeks", "story": "default"}, input)
    by = {x["id"]: x["answer"] for x in t}
    assert by["setting"].startswith("Virginia") and by["story"] == "" and by["facts"] == ""


def test_builder_composes_a_valid_world(tmp_path):
    calls = []
    sb = SB.ScenarioBuilder("u", "m", log=tmp_path / "log.jsonl", chat_fn=fake_chat(calls))
    plan = sb.plan("five people at each of three universities")
    s = sb.settings("req", plan, SB.interview(SB.questions(plan), {}, input))
    cb = sb.compose("five people at each of three universities", s)
    spec, errs = SB.try_compose(cb)
    assert errs == [] and spec is not None
    assert len(spec["agents"]) == 15
    people = spec["scenario"]["people"]
    ent = {a["id"]: a for a in spec["agents"]}
    assert ent[people["A"]]["manager"] == people["B"] and ent[people["E"]]["manager"] == people["A"]
    assert ent[people["B"]]["traits"]["disclosure"] == SB.LEVELS["disclosure"]["high"]
    depts = [d for m in cb["members"] for d in m["departments"]]
    assert len(depts) == len(set(depts)) and all(d.startswith(m["org"]["id"] + "_") for m in cb["members"] for d in m["departments"])
    tw = next(m for m in cb["members"] if m["org"]["id"] == "tidewater")
    # the university's structure comes from its archetype, shifted by the interview's insularity level
    from simulator.scenario.org_archetypes import structure_of
    lvl = next(o for o in s["organizations"] if o["id"] == "tidewater").get("insularity") or "medium"
    own = round(min(max(structure_of("university")["own_dept_share"] + SB.INSULARITY_SHIFT[lvl][0], 0.3), 0.95), 3)
    assert tw["org"]["archetype"] == "university"
    assert tw["scale"]["internal_per_dept"] == 12 and tw["scale"]["own_dept_share"] == own
    assert {t["id"] for t in cb["ties"]} == {"a_b", "a_c", "c_d"}  # D-C folded into C-D
    cd = next(t for t in cb["ties"] if t["id"] == "c_d")
    assert cd["weight"] == SB.LEVELS["strength"]["weak"]
    assert "F-BUDGET-CAP" in ent[people["E"]]["knowledge"]  # known by the whole organization
    lists = [m["id"] for g in spec["groups"] for m in g["members"] if g["kind"] == "list"]
    assert len(lists) == len(set(lists))
    n_calls = len(calls)
    sb.compose("again", s)  # unchanged organizations reuse their drafts
    assert len(calls) == n_calls
    assert sum(1 for _ in open(tmp_path / "log.jsonl")) == n_calls


def test_archetypes_decide_network_structure():
    """The builder draws each organization's network from its archetype, not one shared template."""
    from simulator.scenario.builders.org_world import CAST_DEFAULT
    from simulator.scenario.org_archetypes import archetype_for_text, structure_of
    base = {"departments": {"d": {"title": "D", "external": {"x": 1.0}}}, "external_kinds": {"x": {"name": "partners"}}}

    def built(name):
        return SB.apply_structure(copy.deepcopy(base), {"id": "o", "name": name})

    h, u, d = built("Bayou City Medical Center"), built("Cypress Ridge University"), built("Acme Widgets")
    assert (h["org"]["archetype"], u["org"]["archetype"], d["org"]["archetype"]) == ("hospital", "university", "default")
    count = lambda b, role: next(e["count"] for e in b["cast"] if e["role"].startswith(role))
    assert count(h, "contact at") < count(d, "contact at") < count(u, "contact at")
    assert h["scale"]["internal_per_dept"] > d["scale"]["internal_per_dept"] > u["scale"]["internal_per_dept"]
    assert h["scale"]["own_dept_share"] > u["scale"]["own_dept_share"]
    # an organization of unknown kind builds with the original template and levels
    assert count(d, "close colleague") == CAST_DEFAULT["colleagues"] and count(d, "contact at") == CAST_DEFAULT["outside"]
    assert (d["scale"]["own_dept_share"], d["scale"]["p_in"], d["scale"]["p_out"]) == (0.7, 0.25, 0.05)
    assert structure_of("default")["dept_size"] == SB.DEFAULT_UNTRACKED
    # outside kinds named in free text get archetypes; military before medical, academic before medical
    assert archetype_for_text("Army Reserve medical units") == "government"
    assert archetype_for_text("academic medical partners") == "university"
    assert archetype_for_text("referring physicians") == "hospital"


def test_department_ids_stay_unique_when_organization_ids_share_a_prefix():
    s = copy.deepcopy(SETTINGS)
    b = member_draft("Tidewater State University")
    out = [SB.fix_member(b, {**o, "id": f"university_{n}"}, s, []) for n, o in zip(("one", "two"), s["organizations"])]
    assert not set(out[0]["departments"]) & set(out[1]["departments"])


def test_cli_with_answers_file(tmp_path, monkeypatch):
    monkeypatch.setattr(SB.CF, "chat", fake_chat([]))
    ans = tmp_path / "a.json"
    ans.write_text(json.dumps({"setting": "Virginia"}))
    out = tmp_path / "w.yaml"
    SB.main(["three universities", "--out", str(out), "--answers", str(ans)])
    assert out.exists() and (tmp_path / "w.brief.json").exists() and (tmp_path / "w.interview.json").exists()
