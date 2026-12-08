"""Scenario builder: a plain-language request -> an interview -> one validated multi-organization scenario.

  python -m simulator.scenario.scenario_builder "five people at each of three universities, 15 tracked" \
      --out simulator/scenario/scenarios/x.yaml [--answers answers.json | --defaults] [--questions-only]
      [--llm-url URL --llm-model NAME] [--seed N]

1. plan       the LLM reads the request and names what it states: organizations, tracked people per
              organization, individuals the author singled out, period and place; it may add up to three
              questions of its own.
2. interview  questions come from the plan, each with a default (Enter, `default`, or an absent answer takes
              it): the setting, the story, who knows what; per organization its shape, its background
              (untracked) population, how insular it is and who outside it people deal with; per named person
              (up to NAMED_MAX of them) role, network size, disclosure and manager; past that, and for every
              unnamed tracked group, distributions (role mix, spread of network size and disclosure); ties.
3. interpret  the LLM turns the transcript into settings (`SETTINGS_SCHEMA`) in words (small/medium/wide,
              weak/medium/strong, ...); `LEVELS` maps the words onto parameters, so every number has one
              documented default.
4. build      each organization is drafted by the single-organization configurator (the same LLM loop and
              builder that write every company world), then fixed up deterministically (ids, scale, pinned
              people) and composed by `builders/multi_world.py`; the composite is validated and trial-built.

Interactive mode (a terminal and no --answers) asks the questions one by one, shows a summary, and takes
changes in plain language. Every LLM call is logged (`<out>.builder.jsonl`); the transcript, settings and
composite brief are saved next to the spec, so the scenario rebuilds without the LLM:
  python -m simulator.scenario.builders.multi_world <out>.brief.json --out <out>
The composed world is staffed (simulator/institutions/staffing.py, `--staffing on|off`, default on): every
member of a modeled organization holds a position. Organization drafts stay unstaffed; the composite is staffed,
then validated and trial-built.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from simulator.scenario import configurator as CF
from simulator.scenario import org_archetypes as OA
from simulator.scenario.builders.multi_world import build_multi
from simulator.scenario.builders.org_world import (add_staffing_args, default_cast, dump_spec, population_report,
                                                   rebuild_flags, staffing_note, staffing_seed)

NAMED_MAX = 12  # individuals asked about one by one; past this, the interview asks for distributions

# word -> parameter: the one place the interview's vocabulary meets the simulator's numbers
LEVELS = {
    "network": {"small": 0.5, "medium": 1.0, "wide": 3.0},  # pinned sociability (contact counts, activity)
    "disclosure": {"low": 0.5, "medium": 1.0, "high": 1.8},  # Traits.disclosure
    "spread": {"low": 0.5, "medium": 1.0, "high": 1.5},  # log-scale sd of sociability / disclosure in a group
    "insularity": {"low": {"own_dept_share": 0.5, "p_in": 0.15, "p_out": 0.08},
                   "medium": {"own_dept_share": 0.7, "p_in": 0.25, "p_out": 0.05},
                   "high": {"own_dept_share": 0.9, "p_in": 0.35, "p_out": 0.02}},
    "outward": {"low": 0.5, "medium": 1.0, "high": 2.0},  # multiplies every department's outside-contact medians
    "strength": {"weak": 0.2, "medium": 0.5, "strong": 0.9},  # tie weight
    "salience": {"low": 1.0, "medium": 2.0, "high": 3.0},  # claim salience
    # indirect exposure (simulator/society/exposure.py): an organization's sensitivity to a channel, an event's
    # intensity through it; the E3 four-level scale of the 2026-12-08 exposure design
    "exposure": {"none": 0.0, "low": 0.25, "moderate": 0.5, "high": 0.75, "direct": 1.0},
}
EXPOSURE_CHANNELS = ("diaspora", "energy", "supply", "attention")
# references a member brief resolves (org_world): an item that uses one belongs to that member, not to the world
MEMBER_REF = re.compile(r"@(lead|tracked|head|ext)\(")
DEFAULT_UNTRACKED = 20  # the default archetype's dept_size (org_archetypes.STRUCTURE)
# insularity level -> (shift of own-department share, multiplier of p_in, multiplier of p_out) around the
# organization's archetype; for the default archetype these give the old absolute LEVELS["insularity"] values
INSULARITY_SHIFT = {"low": (-0.2, 0.6, 1.6), "medium": (0.0, 1.0, 1.0), "high": (0.2, 1.4, 0.4)}
# fictional organization names: an organization the author does not name gets one of these, never the LLM's pick
# (which tends to be a real institution)
_NAME_A = ["Brightwater", "Calder", "Dunmore", "Fenwick", "Glenhollow", "Harrowgate", "Kestrel", "Larkspur", "Marrow",
           "Northcote", "Oakhaven", "Pellham", "Quarry", "Ravenmoor", "Stonebridge", "Thistledown", "Umberfield",
           "Wrenfield", "Yarrow", "Ashcombe"]
_NAME_B = ["Vale", "Ridge", "Hollow", "Crossing", "Point", "Reach", "Downs", "Fork", "Landing", "Heights"]

PLAN_SCHEMA = {
    "type": "object", "required": ["theme", "organizations", "people"],
    "properties": {
        "theme": {"type": "string"}, "place": {"type": ["string", "null"]}, "timezone": {"type": ["string", "null"]},
        "start": {"type": ["string", "null"]}, "days": {"type": ["integer", "null"]},
        "total_tracked": {"type": ["integer", "null"]},
        "organizations": {"type": "array", "items": {"type": "object", "required": ["id", "name", "kind"], "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}, "kind": {"type": "string"},
            "n_tracked": {"type": ["integer", "null"]}, "notes": {"type": "string"}}}},
        "people": {"type": "array", "items": {"type": "object", "required": ["key", "org"], "properties": {
            "key": {"type": "string"}, "org": {"type": "string"}, "role": {"type": ["string", "null"]},
            "notes": {"type": "string"}}}},
        "extra_questions": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    },
}
_W = lambda *xs: {"type": "string", "enum": list(xs)}  # noqa: E731
_EXPOSURE = {"type": "object", "properties": {c: _W(*LEVELS["exposure"]) for c in EXPOSURE_CHANNELS}}
SETTINGS_SCHEMA = {
    "type": "object", "required": ["setting", "topics", "organizations", "people", "ties", "facts", "events"],
    "properties": {
        "setting": {"type": "object", "required": ["place", "timezone", "start", "days"], "properties": {
            "place": {"type": "string"}, "timezone": {"type": "string"}, "start": {"type": "string"},
            "days": {"type": "integer"}, "holidays": {"type": "array", "items": {"type": "string"}},
            "collection_lag_days": {"type": ["integer", "null"]},
            "calendars": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "string"}}}}},
        "topics": {"type": "array", "items": {"type": "string"}},
        "organizations": {"type": "array", "items": {"type": "object", "required": ["id", "name", "kind", "n_tracked"], "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}, "kind": {"type": "string"},
            "n_tracked": {"type": "integer"}, "description": {"type": "string"},
            "departments": {"type": "array", "items": {"type": "string"}},
            "untracked_per_department": {"type": "integer"},
            "insularity": _W("low", "medium", "high"), "outward": _W("low", "medium", "high"),
            "outside": {"type": "array", "items": {"type": "string"}},
            "group_roles": {"type": "array", "items": {"type": "string"}},
            "network_spread": _W("low", "medium", "high"), "disclosure": _W("low", "medium", "high"),
            "disclosure_spread": _W("low", "medium", "high"), "exposure": _EXPOSURE}}},
        "people": {"type": "array", "items": {"type": "object", "required": ["key", "org", "role", "network", "disclosure"], "properties": {
            "key": {"type": "string"}, "org": {"type": "string"}, "department": {"type": "string"},
            "role": {"type": "string"}, "network": _W("small", "medium", "wide"),
            "disclosure": _W("low", "medium", "high"), "reports_to": {"type": ["string", "null"]},
            "network_value": {"type": ["number", "null"]}, "disclosure_value": {"type": ["number", "null"]},
            "concerns": {"type": "object", "additionalProperties": {"type": "number"}}}}},
        "ties": {"type": "array", "items": {"type": "object", "required": ["from", "to", "strength"], "properties": {
            "from": {"type": "string"}, "to": {"type": "string"}, "strength": _W("weak", "medium", "strong"),
            "type": _W("colleague", "collaborator", "manager", "friend", "client", "vendor"),
            "weight": {"type": ["number", "null"]}}}},
        "facts": {"type": "array", "items": {"type": "object", "required": ["id", "content", "known_by"], "properties": {
            "id": {"type": "string"}, "content": {"type": "string"}, "topics": {"type": "array", "items": {"type": "string"}},
            "salience": _W("low", "medium", "high"), "known_by": {"type": "array", "items": {"type": "string"}},
            "leads_of": {"type": "array", "items": {"type": "string"}}, "category": {"type": "string"},
            "protected": {"type": "boolean"}}}},
        "events": {"type": "array", "items": {"type": "object", "required": ["id", "at", "scope", "content"], "properties": {
            "id": {"type": "string"}, "at": {"type": "string"}, "scope": _W("world", "nation", "city", "org", "personal"),
            "org": {"type": ["string", "null"]}, "orgs": {"type": "array", "items": {"type": "string"}},
            "people": {"type": "array", "items": {"type": "string"}}, "places": {"type": "array", "items": {"type": "string"}},
            "content": {"type": "string"}, "topics": {"type": "array", "items": {"type": "string"}},
            "category": {"type": "string"}, "severity": {"type": "number"}, "exposure": _EXPOSURE,
            "promote": {"type": "array", "items": {"type": "string"}}}}},
        "scripted": {"type": "array", "items": {"type": "object", "required": ["at", "from", "to", "act"], "properties": {
            "at": {"type": "string"}, "org": {"type": ["string", "null"]}, "from": {"type": "string"},
            "to": {"type": "array", "items": {"type": "string"}}, "cc": {"type": "array", "items": {"type": "string"}},
            "act": {"type": "string"}, "noun": {"type": "string"}, "due": {"type": ["string", "null"]},
            "effort": {"type": ["number", "null"]}, "claims": {"type": "array", "items": {"type": "string"}},
            "topics": {"type": "array", "items": {"type": "string"}}, "category": {"type": "string"}}}},
        "outside_ties": {"type": "array", "items": {"type": "object", "required": ["org", "from", "to"], "properties": {
            "org": {"type": "string"}, "from": {"type": "string"}, "to": {"type": "string"},
            "type": _W("colleague", "collaborator", "manager", "friend", "client", "vendor"),
            "strength": _W("weak", "medium", "strong"), "weight": {"type": ["number", "null"]}}}},
        "fact_sharing": {"type": "object", "properties": {"claim_choice": {"type": "string"},
                                                          "disclosure": {"type": "number"},
                                                          "recall_half_life_days": {"type": "number"}}},
        "conditions": {"type": "array", "items": {"type": "object", "required": ["path"], "properties": {
            "path": {"type": "string"},
            "topics": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "string"}}}}}},
    },
}

PLAN_RULES = """TASK: plan. You read an author's request for an email simulation and report ONLY what it states, as JSON.
- organizations: every organization the request names or counts ("three universities" -> three entries). id snake_case;
  name: the name the author gives; otherwise an invented FICTIONAL name that fits (never a real institution's name);
  kind: university, company, hospital, agency, ...
  n_tracked: tracked people (mailboxes) in THIS organization if stated or implied ("five at each" -> 5), else null.
  A total over all organizations ("fifty people across three universities") goes in total_tracked, not n_tracked.
- people: individuals the author singles out (by letter, name or description), each with its organization id; key: the
  author's label (A, B, ...) or a short one (P1, P2, ...). Do not invent people the author did not single out.
- total_tracked, place, timezone (IANA), start (YYYY-MM-DD), days: only if stated, else null.
- extra_questions: up to three short questions about the simulated world itself (its people, work, relationships or
  events) that a standard interview about setting, events, organizations, people and ties would miss. Never ask why the
  author wants the simulation or how the people are tracked. Usually empty.
Return only the JSON object."""

SETTINGS_RULES = """TASK: settings. Turn an interview about an email simulation into settings, as JSON.
- Use the author's answers. Where an answer is the default or missing, choose what the default text says, fitting the
  request. Never contradict an answer.
- Words, not numbers, for levels: network small|medium|wide, disclosure low|medium|high (how readily someone passes on
  what they know), insularity low|medium|high (work stays inside one's own group), outward low|medium|high (dealings
  with outsiders), spreads low|medium|high (how much the unnamed tracked people vary), tie strength weak|medium|strong.
- organizations: keep the plan's ids; n_tracked counts every tracked person in it, named or not; departments: 1-3
  titles; outside: 2-4 kinds of outside contacts (e.g. "collaborators at other universities", "funding agencies").
- people: every individual the author described (keys as given); role: their job title, from the answers;
  department: one of its organization's department titles; reports_to: another person's key or null.
- ties: between named people only, as the author described them (plus ties implied by reporting lines).
- facts: 4-8 facts that particular people or organizations know at the start (known_by: person keys or organization
  ids); ids like F-SHORT-NAME. Fictional content; a real event appears only if the author states it.
- events: 3-7 events inside the period (at: YYYY-MM-DDTHH:MM). scope org needs org; scope personal needs people.
  ids like ev-short-name. category: one word (academic, operations, crisis, routine, ...).
- topics: 6-12 snake_case topics covering the facts, events and work; family, personal and social are added for you.
- setting.holidays: the answer's dates inside the period (the default: the place's public holidays in the period).
- Optional, only from the author's answers (leave out otherwise): setting.collection_lag_days, setting.calendars {name: [dates]}; facts[].known_by may name "<org id>/<department title>";
  facts[].leads_of: org ids whose department leads know it; facts[].protected (kept back from outsiders);
  events[].orgs for an event of several organizations, events[].places (the places it happens);
  exposure (organizations and events): per channel diaspora|energy|supply|attention one of none|low|moderate|high|direct;
  scripted: messages the author fixes in advance (from/to: person keys, @lead(<department title>), or
  @ext(<outside kind>,<role>)); outside_ties: standing ties to such outside people; network_value,
  disclosure_value and ties[].weight only when the author gives a number.
Return only the JSON object."""


def slug(s: str, n: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:n] or "x"


def questions(plan: dict) -> list[dict]:
    """The interview, derived from the plan: [{id, text, default}]."""
    orgs = plan.get("organizations") or []
    people = plan.get("people") or []
    q = []

    def add(qid, text, default):
        q.append({"id": qid, "text": text, "default": default})
    add("setting", "Where and when does this take place, and for how long?",
        f"{plan.get('place') or 'a place that fits the request'}, starting {plan.get('start') or 'on a Monday in the recent past'}, "
        f"{plan.get('days') or 30} days")
    add("story", "What happens over this period: deadlines, announcements, problems? Name the events and roughly when.",
        "invent 4-6 events that fit")
    add("facts", "What do particular people (or organizations) know at the start that others do not? A fact may be "
        "known to a whole department or to every department lead, and may be kept back from outsiders.",
        "invent 4-8 facts, each known to one or two people")
    add("frame", "Is there a crisis or main storyline? Is it inside the organizations, outside and reaching them "
        "directly, or outside and reaching them only indirectly?", "no crisis: ordinary work with its deadlines")
    add("holidays", "Which holidays fall in the period (days the organizations close or run reduced)?",
        "the public holidays of the place inside the period")
    add("calendars", "Which recurring dates does the work follow (proposal deadlines, grade deadlines, budget dates)?",
        "none beyond the story's own deadlines")
    add("scripted", "Must any message happen at a fixed time (who writes to whom, when, asking for what)?", "none")
    add("collection", "When is the mail collected? By default the tracked mailboxes are stored as they are at the end "
        "of the period; give a delay in days if they are collected later.", "at the end of the period")
    n_named = {o["id"]: sum(p["org"] == o["id"] for p in people) for o in orgs}
    for o in orgs:
        nm, n = o["name"], o.get("n_tracked")
        add(f"org.{o['id']}.shape", f"{nm}: what kind of {o.get('kind', 'organization')} is it, and which departments or groups matter?",
            f"a typical {o.get('kind', 'organization')}; 1-2 departments that fit")
        add(f"org.{o['id']}.background", f"{nm}: besides its tracked people, which roles around them matter (a chair, "
            "an administrator, students, outside collaborators)? Their numbers follow from the roles.",
            f"the usual roles in a {o.get('kind', 'organization')}")
        add(f"org.{o['id']}.insularity", f"{nm}: do people mostly work inside their own group, or across groups "
            "(insularity low / medium / high)?", "medium")
        add(f"org.{o['id']}.outside", f"{nm}: who outside it do people deal with, and how much (outward low / medium / high)?",
            f"the outside contacts a {o.get('kind', 'organization')} has; medium")
        add(f"org.{o['id']}.exposure", f"{nm}: how does outside news reach it: through staff with family or origin "
            "abroad (diaspora), energy prices, supplies, or plain attention? For each: none / low / moderate / high / "
            "direct, with a reason.", "none")
        unnamed = (n or 0) - n_named[o["id"]]
        if unnamed > 0 or n is None:
            what = f"the other {unnamed} tracked people" if n is not None else "its tracked people"
            add(f"org.{o['id']}.group", f"{nm}: {what}: what roles, how much do their network sizes vary, and how readily "
                "do they share what they know (spread low / medium / high; disclosure low / medium / high)?",
                "roles that fit; medium spread; medium disclosure")
    if people and len(people) <= NAMED_MAX:
        for p in people:
            add(f"person.{p['key']}", f"{p['key']} ({p['org']}{', ' + p['role'] if p.get('role') else ''}): role, network "
                "(small / medium / wide), how readily they pass on what they know (low / medium / high), and whom they report to?",
                "a role that fits; medium; medium; the senior person of their group")
    elif people:
        add("people.general", f"You singled out {len(people)} people. In general: their roles, how their network sizes "
            "and willingness to share vary, and who reports to whom?", "roles that fit; medium spread; reporting by seniority")
    elif sum(o.get("n_tracked") or 5 for o in orgs) <= 30:
        add("people.any", "Are there particular people you want to describe individually (give them letters or names)?",
            "no; every tracked person comes from the group descriptions")
    if len(people) >= 2:
        keys = ", ".join(p["key"] for p in people)
        add("ties", f"Among {keys}: who works with whom, and how strongly (weak / medium / strong)? Mention any link "
            "you want to vary between runs.", "ties that follow from roles and reporting lines; medium")
    for i, x in enumerate(plan.get("extra_questions") or []):
        add(f"extra.{i}", x, "your best judgment")
    return q


class ScenarioBuilder:
    def __init__(self, url: str, model: str, log: Path | None = None, seed: int = 0, chat_fn=None,
                 max_rounds: int = 4) -> None:
        self.url, self.model, self.log, self.seed = url, model, log, seed
        self.chat_fn = chat_fn or CF.chat
        self.max_rounds = max_rounds
        self.calls = 0
        self._drafts: dict[str, dict] = {}

    def _call(self, purpose: str, system: str, user: str, schema: dict) -> dict:
        t0 = time.time()
        self.calls += 1
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        out = self.chat_fn(self.url, self.model, msgs, seed=self.seed * 1000 + self.calls, schema=schema)
        if self.log is not None:
            with self.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"purpose": purpose, "model": self.model, "seconds": round(time.time() - t0, 1),
                                    "messages": msgs, "output": out}) + "\n")
        return CF.parse_json(out)

    def plan(self, request: str) -> dict:
        p = self._call("plan", PLAN_RULES, f"Request:\n{request}", PLAN_SCHEMA)
        taken = set()
        for i, o in enumerate(p.get("organizations") or []):
            if not o.get("name") or o["name"].lower() not in request.lower():
                kind = (o.get("kind") or "organization").strip()
                for j in range(len(_NAME_A) * len(_NAME_B)):
                    h = int(hashlib.sha1(f"{request}|{i}|{j}".encode()).hexdigest(), 16)
                    nm = f"{_NAME_A[h % len(_NAME_A)]} {_NAME_B[(h // 97) % len(_NAME_B)]} {kind.title()}"
                    if nm not in taken:
                        break
                o["name"] = nm
            taken.add(o["name"])
            o["id"] = slug(o.get("id") or o["name"], 20)
        orgs = p.get("organizations") or []
        tot = p.get("total_tracked")
        if tot and orgs and all(o.get("n_tracked") for o in orgs) and sum(o["n_tracked"] for o in orgs) != tot:
            for o in orgs:  # the counts contradict the stated total: the total wins, split as evenly as possible
                o["n_tracked"] = None
        if p.get("total_tracked") and any(o.get("n_tracked") is None for o in p["organizations"]):
            free = p["total_tracked"] - sum(o.get("n_tracked") or 0 for o in p["organizations"])
            open_ = [o for o in p["organizations"] if o.get("n_tracked") is None]
            for i, o in enumerate(open_):
                o["n_tracked"] = max(1, free // len(open_) + (i < free % len(open_)))
        return p

    def settings(self, request: str, plan: dict, transcript: list[dict], changes: list[str] = ()) -> dict:
        qa = "\n".join(f"Q ({x['id']}): {x['text']}\nA: {x['answer'] if x.get('answer') else 'default: ' + x['default']}"
                       for x in transcript)
        ch = ("\n\nLater changes from the author (they override the answers):\n- " + "\n- ".join(changes)) if changes else ""
        s = self._call("settings", SETTINGS_RULES, f"Request:\n{request}\n\nPlan:\n{json.dumps(plan)}\n\nInterview:\n{qa}{ch}",
                       SETTINGS_SCHEMA)
        return s

    # ---- one organization through the single-organization configurator
    def draft_org(self, o: dict, s: dict) -> dict:
        st = s["setting"]
        desc = (f"{o['name']}, a {o.get('kind', 'organization')} in {st['place']}. {o.get('description', '')} "
                f"Departments: {', '.join(o.get('departments') or ['one that fits'])}. "
                f"Outside contacts: {', '.join(o.get('outside') or ['those that fit'])}. "
                f"Tracked mailboxes: {o['n_tracked']}. Period: {st['start']} for {st['days']} days. "
                f"Use department ids that start with '{o['id']}_'. Use topics from: {', '.join(s['topics'])}.")
        key = hashlib.sha1(desc.encode()).hexdigest()
        if key in self._drafts:
            return copy.deepcopy(self._drafts[key])
        cfg = CF.Configurator(self.url, self.model, log=self.log, seed=self.seed * 100 + len(self._drafts),
                              max_rounds=self.max_rounds, chat_fn=self.chat_fn)
        b = cfg.draft(desc)
        b, _ = cfg.settle(b, {}, fix=lambda x: fix_member(x, o, s, [], final=False))
        self._drafts[key] = copy.deepcopy(b)
        return b

    def compose(self, request: str, s: dict) -> dict:
        members = []
        for o in s["organizations"]:
            people = [p for p in s["people"] if p["org"] == o["id"]]
            members.append(fix_member(self.draft_org(o, s), o, s, people))
        return composite(request, s, members)


def _rename_dept(b: dict, old: str, new: str) -> dict:
    t = json.dumps(b)
    t = re.sub(r"@(lead|tracked|head)\(" + re.escape(old) + r"([,)])", lambda m: f"@{m.group(1)}({new}{m.group(2)}", t)
    t = t.replace(f'"list_{old}"', f'"list_{new}"')
    b = json.loads(t)
    b["departments"] = {(new if d == old else d): v for d, v in b["departments"].items()}
    if old in (b.get("knowledge") or {}):
        b["knowledge"][new] = b["knowledge"].pop(old)
    b["report_to_top"] = [new if d == old else d for d in b.get("report_to_top") or []]
    for L in b.get("lists") or []:
        L["departments"] = [new if d == old else d for d in L.get("departments") or []]
    return b


def fix_member(b: dict, o: dict, s: dict, people: list[dict], final: bool = True) -> dict:
    """Deterministic fix-ups of an LLM-drafted organization brief: ids unique in the world, the interview's scale
    and levels, pinned people; world content (facts, events) lives in the composite. Idempotent except the
    outward scaling of outside-contact counts, which only the final pass (final=True) applies."""
    b = copy.deepcopy(b)
    oid = o["id"]
    pre = oid + "_"  # the full id: a shortened one collides (university_one, university_two, ...)
    for d in list(b.get("departments") or {}):
        if not d.startswith(pre):
            b = _rename_dept(b, d, slug(pre + d, 30))
    b["id"], b["name"] = oid, o["name"]
    short = (b.get("org") or {}).get("short") or "".join(w[0] for w in o["name"].split()).upper()
    b["org"] = {"id": oid, "name": o["name"], "short": short,
                **({"archetype": (b.get("org") or {})["archetype"]} if (b.get("org") or {}).get("archetype") else {})}
    if o.get("exposure"):
        b["org"]["exposure"] = {c: LEVELS["exposure"][w] for c, w in o["exposure"].items() if w in LEVELS["exposure"]}
    old_all = (b.get("all_list") or {}).get("id")
    if old_all and old_all != f"list_all_{oid}":
        b = json.loads(json.dumps(b).replace(f'"{old_all}"', f'"list_all_{oid}"'))
    b["all_list"] = {"id": f"list_all_{oid}", "name": f"{short} (all)"}
    # broadcaster and list ids are referenced elsewhere (broadcast rules, list_posters): rename every reference
    ren = {bc["id"]: slug(pre + bc["id"], 40) for bc in b.get("broadcasters") or [] if not bc["id"].startswith(pre)}
    ren |= {L["id"]: slug(f"list_{pre}{L['id'].removeprefix('list_')}", 40)
            for L in b.get("lists") or [] if not L["id"].startswith(f"list_{pre}")}
    if ren:
        t = json.dumps(b)
        for old, new in ren.items():
            t = t.replace(f'"{old}"', f'"{new}"')
        b = json.loads(t)
    outward = LEVELS["outward"][o.get("outward") or "medium"]
    if final:
        for v in (b.get("departments") or {}).values():
            v["external"] = {k: round(float(x) * outward, 2) for k, x in (v.get("external") or {}).items()}
    b["scale"] = {**(b.get("scale") or {}), "k": int(o["n_tracked"]),
                  "p_head": 0.6, "hubs": max(1, int(o["n_tracked"]) // 8), "hub_out": max(2, min(20, int(o["n_tracked"]) // 2)),
                  "sociability_sigma": LEVELS["spread"][o.get("network_spread") or "medium"],
                  "disclosure_mean": LEVELS["disclosure"][o.get("disclosure") or "medium"],
                  "disclosure_sigma": 0.5 * LEVELS["spread"][o.get("disclosure_spread") or "medium"]}
    for f in ("claims", "timeline", "scripted", "extra_ties"):
        b[f] = []
    b["knowledge"], b["lead_knowledge"] = {}, []
    b.setdefault("setting", {})["domain"] = f"{oid.replace('_', '')}.example"
    depts = list(b.get("departments") or {})
    title = {v["title"].lower(): d for d, v in (b.get("departments") or {}).items()}
    pins = {}
    keys = {p["key"] for p in people}
    for p in people:
        d = title.get((p.get("department") or "").lower()) or (p.get("department") if p.get("department") in depts else depts[0])
        soc = p.get("network_value") if p.get("network_value") is not None else LEVELS["network"][p.get("network") or "medium"]
        dis = (p.get("disclosure_value") if p.get("disclosure_value") is not None
               else LEVELS["disclosure"][p.get("disclosure") or "medium"])
        pv = {"department": d, "role": p.get("role") or None, "sociability": float(soc),
              "concerns": dict(p["concerns"]) if p.get("concerns") else None, "traits": {"disclosure": float(dis)}}
        if p.get("reports_to") in keys:
            pv["manager"] = f"@person({p['reports_to']})"
        pins[p["key"]] = {k: v for k, v in pv.items() if v is not None}
    # a manager is listed before the people reporting to them, so the senior person takes the department's first slot
    order = sorted(pins, key=lambda k: (pins[k].get("manager") is not None, k))
    b["people"] = {k: pins[k] for k in order}
    per = {}
    for k in order:
        per[pins[k]["department"]] = per.get(pins[k]["department"], 0) + 1
    need = sum(max(per.get(d, 0), 1) for d in depts) if depts else 1
    if b["scale"]["k"] < need:
        b["scale"]["k"] = need
    # departments are filled round robin: make sure each department's pinned people fit its share of k
    k = b["scale"]["k"]
    while any(per.get(d, 0) > len(range(i, k, len(depts))) for i, d in enumerate(depts)):
        k += 1
    b["scale"]["k"] = k
    b["topics"] = list(dict.fromkeys([*(b.get("topics") or []), *s["topics"], "family", "personal", "social"]))
    # D12: only K is given; the untracked people emerge from the cast template
    apply_structure(b, o)
    CF.autofix(b)
    return b


def apply_structure(b: dict, o: dict) -> dict:
    """The organization's archetype decides its network structure (here) and its behaviour (at generation):
    archetype of the organization and of its outside kinds, department size, insularity and the cast counts
    (org_archetypes.STRUCTURE). The interview's levels shift around the archetype ("medium" = typical of its
    kind); an explicit untracked_per_department wins. In place; returns b."""
    org = b.setdefault("org", {})
    arch = (o.get("archetype") or org.get("archetype")
            or OA.archetype_for_text(f"{o.get('name') or org.get('name', '')} {o.get('kind', '')}") or "default")
    if arch not in OA.ARCHETYPES:
        arch = "default"
    org["archetype"] = arch
    for kd, v in (b.get("external_kinds") or {}).items():  # outside organizations get their own archetypes
        if not v.get("archetype"):
            a2 = OA.archetype_for_text(f"{v.get('name', '')} {kd}")
            if a2:
                v["archetype"] = a2
    struct = OA.structure_of(arch)
    sh_own, m_in, m_out = INSULARITY_SHIFT[o.get("insularity") or "medium"]
    b.setdefault("scale", {}).update(
        internal_per_dept=int(o.get("untracked_per_department") or struct["dept_size"]),
        own_dept_share=round(min(max(struct["own_dept_share"] + sh_own, 0.3), 0.95), 3),
        p_in=round(struct["p_in"] * m_in, 4), p_out=round(struct["p_out"] * m_out, 4))
    outward = LEVELS["outward"][o.get("outward") or "medium"]
    b["cast"] = default_cast(b, outward, {k: struct[k] for k in ("colleagues", "occasional", "outside", "family")})
    return b


def restructure(cb: dict, settings: dict | None = None) -> dict:
    """Re-apply the archetype's network structure (apply_structure) to every member of a saved composite brief;
    the LLM's drafts, pinned people and the composite's world content stay as they are. Levels come from the
    interview's settings when given (organizations matched by id), else they are typical of the archetype."""
    cb = copy.deepcopy(cb)
    orgs = {o["id"]: o for o in (settings or {}).get("organizations") or []}
    for m in cb["members"]:
        o = orgs.get(m["org"]["id"]) or {"id": m["org"]["id"], "name": m["org"].get("name") or m.get("name", "")}
        apply_structure(m, o)
    return cb


def valid_timezone(tz: str | None, fallback: str = "America/New_York") -> str:
    from zoneinfo import ZoneInfo
    try:
        ZoneInfo(str(tz))
        return str(tz)
    except Exception:  # noqa: BLE001 - any unusable name
        print(f"[scenario builder] timezone {tz!r} is not an IANA name; using {fallback}", file=sys.stderr)
        return fallback


def composite(request: str, s: dict, members: list[dict]) -> dict:
    """The composite brief: the members plus what crosses them. An item that uses a member-level reference
    (@lead, @ext, @tracked, @head; MEMBER_REF) or member-level knowledge (a department, the department leads) goes
    into that member's brief, which org_world resolves; everything else is world content."""
    s["setting"]["timezone"] = valid_timezone(s["setting"].get("timezone"))
    keys = {p["key"] for p in s["people"]}
    org_ids = [m["org"]["id"] for m in members]
    by_org = {m["org"]["id"]: m for m in members}
    topics = list(dict.fromkeys([*s["topics"], "family", "personal", "social"]))
    st = s["setting"]
    cats = ["routine", "operations", "crisis", "personal", "social"]

    def member_for(org: str | None) -> dict | None:
        return by_org.get(org) or (members[0] if len(members) == 1 else None)

    def person(x: str) -> str:
        return f"@person({x})" if x in keys else x

    def dept_ref(x: str) -> str:
        """@lead(<department title>) -> @lead(<department id>) in whichever member has that title."""
        def sub(m):
            kind, arg = m.group(1), m.group(2)
            for mb in members:
                for d, v in (mb.get("departments") or {}).items():
                    if arg in (d, v.get("title")):
                        return f"@{kind}({d}{m.group(3)}"
            return m.group(0)
        return re.sub(r"@(lead|tracked|head)\(([^,)]+)([,)])", sub, x)

    timeline, member_items = [], []
    for e in s.get("events") or []:
        cat = slug(e.get("category") or "routine", 20)
        cats.append(cat)
        at = e["at"][:16] if len(e["at"]) >= 16 else e["at"][:10] + "T09:00"
        if at.endswith("T00:00"):  # a date without a time of day: the working morning
            at = at[:11] + "09:00"
        ev = {"id": e["id"] if e["id"].startswith("ev-") else "ev-" + slug(e["id"]).replace("_", "-"), "at": at,
              "category": cat, "severity": float(e.get("severity", 0.4)), "topics": [t for t in e.get("topics") or [] if t in topics]
              or topics[:1], "claims": [{"id": "E-" + slug(e["id"]).upper().replace("_", "-"), "content": dept_ref(e["content"])}]}
        if e.get("claim_id"):
            ev["claims"][0]["id"] = e["claim_id"]
        sc = e.get("scope", "nation")
        eorgs = [x for x in (e.get("orgs") or [e.get("org")]) if x in by_org]
        if sc == "org" and eorgs:
            ev.update(scope="org", orgs=eorgs, teams=list(e.get("teams") or []), channel="org")
        elif sc == "personal" and [k for k in e.get("people") or [] if k in keys]:
            ev.update(scope="personal", affected=[f"@person({k})" for k in e["people"] if k in keys], channel="direct")
        else:
            ev.update(scope="city" if sc == "city" else ("world" if sc == "world" else "nation"), channel="news")
            if e.get("places"):
                ev["places"] = list(e["places"])
            elif sc == "city":
                ev["places"] = [st["place"].split(",")[0]]
        if e.get("exposure"):
            ev["exposure"] = {c: LEVELS["exposure"][w] for c, w in e["exposure"].items() if w in LEVELS["exposure"]}
        if e.get("promote"):
            ev["promote"] = [person(x) for x in e["promote"]]
        target = member_for(e.get("org") or (eorgs[0] if eorgs else None)) if MEMBER_REF.search(json.dumps(ev)) else None
        (target.setdefault("timeline", []).append(ev) if target is not None else timeline.append(ev))
    claims, knowledge = [], {}
    for f in s.get("facts") or []:
        cid = f["id"] if f["id"].startswith("F-") else "F-" + slug(f["id"]).upper().replace("_", "-")
        c = {"id": cid, "content": f["content"], "topics": [t for t in f.get("topics") or [] if t in topics] or topics[:1],
             "category": slug(f.get("category") or "routine", 20)}
        cats.append(c["category"])
        c["salience"] = LEVELS["salience"][f.get("salience") or "high"]
        if f.get("protected"):
            c["protected"] = True
        world_holders, member_holders = [], {}  # member id -> [("dept", id) | ("leads", None)]
        for k in f.get("known_by") or []:
            if k in keys or k in by_org:
                world_holders.append(k)
            elif "/" in k:
                oid, title = k.split("/", 1)
                mb = by_org.get(oid)
                d = next((d for d, v in ((mb or {}).get("departments") or {}).items() if title in (d, v.get("title"))), None)
                if d:
                    member_holders.setdefault(oid, []).append(("dept", d))
        for oid in f.get("leads_of") or []:
            if oid in by_org:
                member_holders.setdefault(oid, []).append(("leads", None))
        if len(member_holders) == 1 and not world_holders:  # held inside one organization only: the member's claim
            oid, hs = next(iter(member_holders.items()))
            mb = by_org[oid]
            mb.setdefault("claims", []).append(c)
            for kind, d in hs:
                if kind == "dept":
                    mb.setdefault("knowledge", {}).setdefault(d, []).append(cid)
                else:
                    mb.setdefault("lead_knowledge", []).append(cid)
            continue
        claims.append(c)
        for k in world_holders:
            knowledge.setdefault(k, []).append(cid)
        for oid, hs in member_holders.items():  # spans organizations: departments as world holders (tracked only)
            for kind, d in hs:
                if kind == "dept":
                    knowledge.setdefault(d, []).append(cid)
                else:
                    by_org[oid].setdefault("lead_knowledge", [])
                    print(f"[scenario builder] fact {cid}: leads_of {oid} with world holders is not supported; "
                          "dropped for the leads", file=sys.stderr)
    ties, seen = [], set()
    org_of = {p["key"]: p["org"] for p in s["people"]}
    for t in s.get("ties") or []:
        a, c = t["from"], t["to"]
        if a in keys and c in keys and a != c and frozenset((a, c)) not in seen:
            seen.add(frozenset((a, c)))
            typ = t.get("type") or ("colleague" if org_of.get(a) == org_of.get(c) else "collaborator")
            if typ == "colleague" and org_of.get(a) != org_of.get(c):
                typ = "collaborator"  # peers at two organizations
            ties.append({"id": slug(f"{a}_{c}"), "from": a, "to": c, "type": typ,
                         "weight": float(t["weight"]) if t.get("weight") is not None
                         else LEVELS["strength"][t.get("strength") or "medium"]})
    scripted = []
    for x in s.get("scripted") or []:
        act = {"at": x["at"][:16], "from": dept_ref(person(x["from"])), "to": [dept_ref(person(y)) for y in x.get("to") or []]}
        if x.get("cc"):
            act["cc"] = [dept_ref(person(y)) for y in x["cc"]]
        act.update(speech_act=x.get("act") or "request", claims=list(x.get("claims") or []),
                   topics=[t for t in x.get("topics") or [] if t in topics] or topics[:1],
                   category=slug(x.get("category") or "routine", 20))
        cats.append(act["category"])
        if x.get("noun"):
            act["task"] = {"noun": x["noun"], **({"due": x["due"][:16]} if x.get("due") else {}),
                           **({"effort": x["effort"]} if x.get("effort") is not None else {})}
        target = member_for(x.get("org")) if MEMBER_REF.search(json.dumps(act)) else None
        (target.setdefault("scripted", []).append(act) if target is not None else scripted.append(act))
    for t in s.get("outside_ties") or []:
        mb = member_for(t.get("org"))
        if mb is None:
            continue
        mb.setdefault("extra_ties", []).append(
            {"from": dept_ref(person(t["from"])), "to": dept_ref(person(t["to"])), "type": t.get("type") or "colleague",
             "weight": float(t["weight"]) if t.get("weight") is not None else LEVELS["strength"][t.get("strength") or "medium"]})
    first = members[0]
    setting = {"place": st["place"], "timezone": st["timezone"], "start": st["start"][:10], "days": int(st["days"]),
               "warmup_days": 3, "personal_domain": (first.get("setting") or {}).get("personal_domain", "mail.example.net")}
    if st.get("holidays"):
        setting["holidays"] = sorted(str(d)[:10] for d in st["holidays"])
    if st.get("collection_lag_days") is not None:
        setting["collection_lag_days"] = int(st["collection_lag_days"])
    cb = {
        "id": slug(s.get("id") or request, 40), "name": request[:120], "core_idea": s.get("core_idea") or request,
        "description": f"{request} (built by the scenario builder; organizations, people and events are fictional)",
        "setting": setting, "topics": topics, "categories": list(dict.fromkeys(cats)), "calibration": {},
        "defaults": {"traits": dict(s["fact_sharing"]) if "fact_sharing" in s else {"claim_choice": "sampled"}},
        "members": members, "ties": ties, "claims": claims, "knowledge": knowledge, "timeline": timeline,
        "scripted": scripted,
    }
    if st.get("calendars"):
        cb["calendars"] = {k: [str(d)[:10] for d in v] for k, v in st["calendars"].items()}
    if s.get("conditions"):  # Q24: a series feeds only topics of the world's taxonomy (DERIVE rule)
        files = json.loads(json.dumps(s["conditions"]))
        for f in files:
            for series, ts in list((f.get("topics") or {}).items()):
                keep = [t for t in ts if t in topics]
                if keep != ts:
                    print(f"[scenario builder] series {series}: topics {sorted(set(ts) - set(keep))} are not in the "
                          "taxonomy; dropped", file=sys.stderr)
                if keep:
                    f["topics"][series] = keep
                else:
                    del f["topics"][series]
        cb["timeline_files"] = files
    return cb


def try_compose(cb: dict, staffing_seed: int | None = 0, seed: int = 0) -> tuple[dict | None, list[str]]:
    """Compose (build seed `seed`), staff (with `staffing_seed`; None: unstaffed), validate and trial-build a
    composite brief."""
    try:
        spec = build_multi(cb, seed=seed, staffing_seed=staffing_seed)
    except (KeyError, ValueError, StopIteration, IndexError, TypeError) as e:
        return None, [f"{type(e).__name__}: {e}"]
    from simulator.scenario.validator import validate
    errs = validate(spec)
    if errs:
        return None, errs[:20]
    try:
        from simulator.scenario.loader import build
    except ImportError as e:  # an environment without the engine's dependencies: the static checks stand
        print(f"[scenario builder] trial build skipped ({e})", file=sys.stderr)
        return spec, []
    try:
        build(spec, seed=0)
    except Exception as e:  # noqa: BLE001
        return None, [f"simulation build error: {type(e).__name__}: {e}"]
    return spec, []


def summary(cb: dict, spec: dict) -> str:
    st = cb["setting"]
    people = spec["scenario"].get("people") or {}
    lo = sum(len(g["members"]) for g in spec["groups"] if g.get("fidelity") == "low")
    rep = population_report(spec)
    lines = [cb["name"], f"  {st['place']}, {st['start']} for {st['days']} days, {st['timezone']}",
             f"  K {rep['K']} tracked, N {rep['N']} untracked high fidelity, M {rep['M']} low fidelity "
             f"(N/K {rep['N/K']}, M/K {rep['M/K']}), {len(spec['organizations'])} organizations"]
    lines += [f"  warning: {w}" for w in rep["warnings"]]
    _ = lo
    for m in cb["members"]:
        sc = m["scale"]
        lines.append(f"  {m['org']['name']}: {sc['k']} tracked; departments " + ", ".join(v["title"] for v in m["departments"].values())
                     + f"; own-department share {sc['own_dept_share']}")
        if m.get("cast"):
            lines.append("    cast: " + "; ".join(f"{e['role']} ({e.get('scope', 'person')}, {e.get('count', 1)}, "
                                                  f"{e.get('fidelity') or ('high' if e.get('regular', True) and e.get('kind') != 'family' else 'low')})"
                                                  for e in m["cast"]))
        for k, pv in (m.get("people") or {}).items():
            lines.append(f"    {k}: {pv.get('role', '?')}, sociability {pv.get('sociability')}, disclosure "
                         f"{pv.get('traits', {}).get('disclosure')}" + (f", reports to {pv['manager'][8:-1]}" if pv.get("manager") else ""))
    if cb["ties"]:
        lines.append("  ties: " + "; ".join(f"{t['from']}-{t['to']} {t['type']} {t['weight']} (--tie {t['id']}=W)" for t in cb["ties"]))
    lines.append("  facts: " + "; ".join(f"{c['id']} ({', '.join(k for k, v in cb['knowledge'].items() if c['id'] in v) or 'nobody'})"
                                         for c in cb["claims"]))
    lines.append("  events: " + "; ".join(f"{e['at']} {e['id']}" for e in cb["timeline"]))
    _ = people
    return "\n".join(lines)


def interview(qs: list[dict], answers: dict | None, ask) -> list[dict]:
    out = []
    for x in qs:
        if answers is not None:
            # an answers file may use a wildcard for the part the plan names (org.*.background, person.*)
            wild = re.sub(r"^(org|person)\.[^.]+", r"\1.*", x["id"])
            a = answers.get(x["id"], answers.get(wild, ""))
        else:
            a = ask(f"\n{x['text']}\n  [default: {x['default']}]\n> ")
        a = (a or "").strip()
        out.append({**x, "answer": "" if a.lower() in ("", "default", "d") else a})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.scenario.scenario_builder")
    ap.add_argument("request", nargs="?")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--restructure", type=Path, default=None,
                    help="a saved composite brief: re-apply the archetypes' network structure in place and rebuild "
                         "--out from it (no LLM)")
    ap.add_argument("--interview", type=Path, default=None, help="with --restructure: the interview's levels")
    ap.add_argument("--answers", type=Path, default=None, help="JSON {question id: answer}; absent ids take the default")
    ap.add_argument("--defaults", action="store_true", help="take every default (no questions)")
    ap.add_argument("--ask", action="store_true", help="ask the questions even when stdin is not a terminal (containers)")
    ap.add_argument("--questions-only", action="store_true", help="print the questions (JSON) and stop")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm-url", default=os.environ.get("PKG_LLM_URL", "http://localhost:8000/v1/chat/completions"),
                    help="any OpenAI-compatible chat endpoint (local vLLM, Ollama, a hosted API); env PKG_LLM_URL; "
                         "a key is read from PKG_LLM_API_KEY or OPENAI_API_KEY")
    ap.add_argument("--llm-model", default=os.environ.get("PKG_LLM_MODEL", "pkg-sim"))
    add_staffing_args(ap)
    a = ap.parse_args(argv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sseed = staffing_seed(a, build_seed=0)  # the world composes at seed 0; --seed seeds the LLM
    if a.restructure:
        s = json.loads(a.interview.read_text())["settings"] if a.interview else None
        cb = restructure(json.loads(a.restructure.read_text()), s)
        spec, errs = try_compose(cb, sseed)
        if spec is None:
            raise SystemExit("the restructured world does not validate:\n" + "\n".join(errs))
        a.restructure.write_text(json.dumps(cb, indent=1) + "\n")
        dump_spec(spec, a.out, f"# Generated by python -m simulator.scenario.builders.multi_world {a.restructure}"
                               f"{rebuild_flags(sseed)} (network structure from org archetypes)\n" + staffing_note(sseed))
        print(json.dumps({"out": str(a.out), "tracked": len(spec["agents"]),
                          "archetypes": {m["org"]["id"]: m["org"]["archetype"] for m in cb["members"]}}))
        return
    if not a.request:
        ap.error("a request is required (or --restructure BRIEF)")
    log = a.out.with_suffix(".builder.jsonl")
    sb = ScenarioBuilder(a.llm_url, a.llm_model, log=log, seed=a.seed)
    plan = sb.plan(a.request)
    qs = questions(plan)
    if a.questions_only:
        print(json.dumps({"plan": plan, "questions": qs}, indent=1))
        return
    answers = json.loads(a.answers.read_text()) if a.answers else ({} if a.defaults or not (a.ask or sys.stdin.isatty()) else None)
    transcript = interview(qs, answers, input)
    changes: list[str] = []
    while True:
        s = sb.settings(a.request, plan, transcript, changes)
        cb = sb.compose(a.request, s)
        spec, errs = try_compose(cb, sseed)
        if spec is None:
            raise SystemExit("the composed world does not validate:\n" + "\n".join(errs))
        print("\n" + summary(cb, spec))
        if answers is not None:
            break
        msg = input("\nchange (or 'save', 'quit')> ").strip()
        if msg.lower() in ("", "save", "s", "ok", "y"):
            break
        if msg.lower() in ("quit", "q"):
            raise SystemExit("not saved")
        changes.append(msg)
    stem = a.out.with_suffix("")
    Path(f"{stem}.interview.json").write_text(json.dumps({"request": a.request, "plan": plan, "transcript": transcript,
                                                          "changes": changes, "settings": s}, indent=1) + "\n")
    Path(f"{stem}.brief.json").write_text(json.dumps(cb, indent=1) + "\n")
    dump_spec(spec, a.out, f"# Generated by python -m simulator.scenario.scenario_builder (model {a.llm_model}). Rebuild: "
                           f"python -m simulator.scenario.builders.multi_world {stem}.brief.json --out {a.out}"
                           f"{rebuild_flags(sseed)}\n" + staffing_note(sseed))
    print(json.dumps({"out": str(a.out), "brief": f"{stem}.brief.json", "interview": f"{stem}.interview.json",
                      "log": str(log), "tracked": len(spec["agents"])}))


if __name__ == "__main__":
    main()
