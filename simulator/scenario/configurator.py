"""Scenario configurator (docs/architecture.md section 7, slot d): natural language -> scenario spec.

  python -m simulator.scenario.configurator "inboxes of 5 people at a hospital during a ransomware attack" \
      --out simulator/scenario/scenarios/hospital.yaml [--interactive] [--k N] [--days D] \
      [--llm-url http://localhost:8000/v1/chat/completions --llm-model pkg-sim]
  python -m simulator.scenario.configurator --from-brief BRIEF.json --out SPEC.yaml [--interactive]

The LLM writes only a compact brief (simulator/scenario/builders/org_world.py,
`BRIEF_SCHEMA`; the meridian_2001 brief is its worked example). The
deterministic builder expands the brief to the full population at Enron
scale, and the scenario validator checks the result. Brief problems
(`check_brief`), builder errors and validator errors go back to the LLM in a
plain refine loop until the spec validates. Interactive mode prints a summary
and takes changes in natural language ("make it 12 tracked people", "add a
regulator inquiry on day 10"), or `save` / `quit`.

Defaults fill what the author leaves out: 30 days with 3 warm-up days, 100
tracked mailboxes (or the number the description names), 150 low-fidelity
staff per department, the Enron calibration profile at run time. The
organization, people and world facts are invented; the configurator is no
source of real-world facts, so real events enter only as the author states
them. Every LLM call is logged next to the output (`<out>.configurator.jsonl`)
and the accepted brief is saved (`<out>.brief.json`), so the spec rebuilds
without the LLM. The written world is staffed (simulator/institutions/staffing.py,
`--staffing on|off`, default on): every member of a modeled organization holds
a position; the refine loop validates and trial-builds the staffed world.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

from simulator.scenario.builders.org_world import (BRIEF_SCHEMA, add_staffing_args, apply_staffing, build_world, check_brief,
                                                   dump_spec, load_brief, rebuild_flags, staffing_note, staffing_seed)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "simulator/scenario/briefs/meridian_2001.json"

RULES = """You configure an email-simulation scenario. Output ONE JSON object: a brief with the same structure as the example brief.
Rules:
- Invent the organization, its outside organizations and every name. Use fictional names and `.example` domains. Never use a real company, agency or person.
- Facts (claims) are short declarative sentences about the invented world. A real-world event appears only if the author's description states it.
- ids are snake_case; claim ids look like F-SHORT-NAME, event ids like ev-short-name, news claim ids like N-SHORT-NAME, org-memo claim ids like O-SHORT-NAME.
- Every topic you use anywhere (concerns, claims, events, nouns, broadcasters) must appear in `topics`. `topics` must include family, personal and social.
- Each department: a title, 3-4 roles with the most senior last, concerns {topic: weight 0-1} (3-5 topics), external {outside kind: median contacts per tracked person}.
- external_kinds: 3-6 kinds of outside organizations. Each kind: group (M2, M3, ... in order; two kinds may share one group), name, n_orgs, staff (people per org), name_parts [[first words], [second words]] for org names, roles, concerns, rel_type (client | vendor | regulator), timezones (IANA), and gov: true only for government bodies, whose name_parts[0] lists one full name per org.
- 4-8 claims; knowledge maps departments to the claim ids their tracked staff know at the start; lead_knowledge lists claims every department's senior person knows.
- timeline: 5-8 events inside the simulated period (setting.start + setting.days), each with id, at (YYYY-MM-DDTHH:MM), category (from categories), severity 0-1, scope (world | nation | city | org | team | personal), topics, channel (news | records | direct | org; org events also carry orgs: [the org id] and teams: []), claims [{id, content}].
- broadcasters: 3-5 automated senders (newsletters, IT notices, reports) to lists (list_<dept id> or the all_list id) or references.
- References: @lead(dept), @tracked(dept,n), @head(dept), @execs, @ext(kind,role) (role must be listed for that kind); inside strings {org(@ext(kind,role))} gives that person's organization name. Use them in scripted acts, event promote lists and extra_ties.
- scale.k is the number of tracked mailboxes (the people whose inboxes the author wants); keep the other scale fields as in the example unless the author asks for a different size.
- setting: place, IANA timezone, start date, days, warmup_days, holidays in the period, domain (the org's .example domain), personal_domain, chat false.
- description may use {k}, {n_key}, {n_lofi} placeholders.
Return only the JSON object."""


def chat(url: str, model: str, messages: list[dict], *, max_tokens: int = 12000, temperature: float = 0.3,
         seed: int = 0, schema: dict | None = None, timeout: float = 900.0) -> str:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "seed": seed}
    if os.environ.get("PKG_NOTHINK") == "1":  # Qwen3-style templates: answer without a thinking block
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "brief", "schema": schema}}
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("PKG_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if key:  # hosted OpenAI-compatible endpoints; local vLLM / Ollama need none
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def parse_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("no JSON object in the reply")
    return json.loads(m.group(0))


def apply_overrides(b: dict, k: int | None = None, days: int | None = None) -> dict:
    if k is not None:
        b.setdefault("scale", {})["k"] = k
    if days is not None:
        b.setdefault("setting", {})["days"] = days
    b.setdefault("setting", {}).setdefault("warmup_days", 3)
    b["setting"].setdefault("chat", False)
    b.setdefault("calibration", {})
    return b


DEFAULT_CATEGORIES = ["crisis", "market", "regulatory", "operations", "routine", "personal", "social"]


def autofix(b: dict) -> list[str]:
    """Mechanical repairs the LLM need not make: add used topics and categories to their
    vocabularies, drop unknown claim ids from knowledge, map invalid scopes and channels to
    defaults. Returns what it changed (logged)."""
    done = []
    topics = b.setdefault("topics", [])
    def need(t, where):
        if isinstance(t, str) and t not in topics:
            topics.append(t)
            done.append(f"added topic {t!r} (used in {where})")
    for t in ("family", "personal", "social"):
        need(t, "personal mail")
    for d, v in (b.get("departments") or {}).items():
        for t in v.get("concerns") or {}:
            need(t, f"department {d}")
    for kd, v in (b.get("external_kinds") or {}).items():
        for t in v.get("concerns") or {}:
            need(t, f"external kind {kd}")
    for t in b.get("exec_concerns") or {}:
        need(t, "exec_concerns")
    for t in b.get("nouns") or {}:
        need(t, "nouns")
    for x in [*(b.get("claims") or []), *(b.get("timeline") or []), *(b.get("broadcasters") or [])]:
        for t in x.get("topics") or []:
            need(t, x.get("id", "?"))
    cats = b.setdefault("categories", list(DEFAULT_CATEGORIES))
    for x in [*(b.get("claims") or []), *(b.get("timeline") or []), *(b.get("broadcasters") or [])]:
        c = x.get("category")
        if isinstance(c, str) and c not in cats:
            cats.append(c)
            done.append(f"added category {c!r}")
    from simulator.agents.profile import REL_TYPES
    for kd, v in (b.get("external_kinds") or {}).items():
        np_ = v.get("name_parts")
        if v.get("gov") and isinstance(np_, list) and np_ and isinstance(np_[0], list) and np_[0] \
                and int(v.get("n_orgs") or 0) > len(np_[0]):
            done.append(f"external kind {kd}: gov n_orgs {v['n_orgs']} -> {len(np_[0])} (one full name per org)")
            v["n_orgs"] = len(np_[0])
        rt = v.get("rel_type")
        if rt is not None and rt not in REL_TYPES:
            new = "collaborator" if "collab" in str(rt) or "partner" in str(rt) or "peer" in str(rt) else "vendor"
            done.append(f"external kind {kd}: rel_type {rt!r} -> {new}")
            v["rel_type"] = new
    for t in b.get("extra_ties") or []:
        if t.get("type", "colleague") not in REL_TYPES:
            done.append(f"extra tie: type {t.get('type')!r} -> colleague")
            t["type"] = "colleague"
    from simulator.scenario.schema import parse_days
    for bc in b.get("broadcasters") or []:
        try:
            parse_days(bc.get("days", "Mon-Fri"))
        except (KeyError, ValueError, AttributeError):
            done.append(f"broadcaster {bc.get('id')}: days {bc.get('days')!r} -> Mon-Fri")
            bc["days"] = "Mon-Fri"
        try:
            float(bc.get("hour", 9))
        except (TypeError, ValueError):
            done.append(f"broadcaster {bc.get('id')}: hour {bc.get('hour')!r} -> 9")
            bc["hour"] = 9
    cids = {c.get("id") for c in b.get("claims") or []}
    for d, ids in list((b.get("knowledge") or {}).items()):
        if d not in (b.get("departments") or {}):
            b["knowledge"].pop(d)
            done.append(f"dropped knowledge for unknown department {d!r}")
            continue
        keep = [c for c in ids if c in cids]
        if keep != ids:
            done.append(f"dropped unknown claims from knowledge[{d}]")
            b["knowledge"][d] = keep
    if b.get("lead_knowledge"):
        b["lead_knowledge"] = [c for c in b["lead_knowledge"] if c in cids]
    for e in b.get("timeline") or []:
        if e.get("scope", "world") not in {"world", "nation", "city", "org", "team", "personal"}:
            done.append(f"event {e.get('id')}: scope {e['scope']!r} -> nation")
            e["scope"] = "nation"
        if e.get("channel", "news") not in {"news", "records", "direct", "org"}:
            done.append(f"event {e.get('id')}: channel {e['channel']!r} -> news")
            e["channel"] = "news"
        if e.get("channel") == "org" and not e.get("orgs") and b.get("org", {}).get("id"):
            e["orgs"], e["teams"] = [b["org"]["id"]], e.get("teams", [])
            done.append(f"event {e.get('id')}: org event gets orgs [{b['org']['id']}]")
    return done


def try_build(b: dict, staffing_seed: int | None = None) -> tuple[dict | None, list[str]]:
    """Build, staff (with `staffing_seed`; None: unstaffed), validate and trial-build a brief."""
    errs = check_brief(b)
    if errs:
        return None, errs
    try:
        spec = apply_staffing(build_world(b), staffing_seed)
    except (KeyError, ValueError, StopIteration, IndexError, TypeError) as e:
        return None, [f"builder error: {type(e).__name__}: {e}"]
    from simulator.scenario.validator import validate
    errs = validate(spec)
    if errs:
        return None, errs[:30]
    try:
        from simulator.scenario.loader import build
    except ImportError as e:  # an environment without the engine's dependencies: the static checks stand
        print(f"[configurator] trial build skipped ({e})", file=sys.stderr)
        return spec, []
    try:  # a trial build of the simulation catches what the static checks miss
        build(spec, seed=0)
    except Exception as e:  # noqa: BLE001 - any build failure goes back to the refine loop
        return None, [f"simulation build error: {type(e).__name__}: {e}"]
    return spec, []


class Configurator:
    def __init__(self, url: str, model: str, log: Path | None = None, seed: int = 0, max_rounds: int = 4,
                 chat_fn=chat, staffing_seed: int | None = None) -> None:
        self.url, self.model, self.log, self.seed, self.max_rounds = url, model, log, seed, max_rounds
        self.staffing_seed = staffing_seed  # None: settle on the unstaffed world (drafts composed later)
        self.chat_fn = chat_fn
        self.example = EXAMPLE.read_text()

    def _call(self, purpose: str, messages: list[dict]) -> dict:
        t0 = time.time()
        self.calls = getattr(self, "calls", 0) + 1  # a fresh seed per call: a repeat prompt must not replay the same reply
        out = self.chat_fn(self.url, self.model, messages, seed=self.seed * 1000 + self.calls, schema=BRIEF_SCHEMA)
        if self.log is not None:
            with self.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"purpose": purpose, "model": self.model, "seconds": round(time.time() - t0, 1),
                                    "messages": messages, "output": out}) + "\n")
        return parse_json(out)

    def _system(self) -> dict:
        return {"role": "system", "content": f"{RULES}\n\nExample brief (an energy-trading firm):\n{self.example}"}

    def draft(self, description: str) -> dict:
        return self._call("draft", [self._system(), {"role": "user", "content":
                                    f"Author's description:\n{description}\n\nWrite the brief."}])

    def revise(self, brief: dict, instruction: str) -> dict:
        return self._call("revise", [self._system(), {"role": "user", "content":
                                     f"Current brief:\n{json.dumps(brief, indent=1)}\n\nAuthor's change:\n{instruction}\n\n"
                                     "Return the complete revised brief."}])

    def repair(self, brief: dict, errs: list[str]) -> dict:
        return self._call("repair", [self._system(), {"role": "user", "content":
                                     f"This brief has problems:\n{json.dumps(brief, indent=1)}\n\nProblems:\n- "
                                     + "\n- ".join(errs) + "\n\nReturn the complete corrected brief."}])

    def settle(self, brief: dict, overrides: dict, fix=None) -> tuple[dict, dict]:
        """Refine until the brief builds into a valid spec (or the round limit). `fix` (brief -> brief) is
        re-applied every round, so deterministic edits survive the LLM's repairs."""
        for rnd in range(self.max_rounds + 1):
            brief = apply_overrides(brief, **overrides)
            if fix is not None:
                brief = fix(brief)
            for msg in autofix(brief):
                print(f"[configurator] autofix: {msg}", file=sys.stderr)
            spec, errs = try_build(brief, self.staffing_seed)
            if spec is not None:
                return brief, spec
            print(f"[configurator] round {rnd}: {len(errs)} problem(s), e.g. {errs[0]}", file=sys.stderr)
            if rnd == self.max_rounds:
                raise SystemExit("could not reach a valid spec:\n" + "\n".join(errs))
            brief = self.repair(brief, errs)
        raise AssertionError


def summary(b: dict, spec: dict) -> str:
    st = b["setting"]
    n = {g["id"]: (g["name"], len(g["members"])) for g in spec["groups"]}
    lo = sum(len(g["members"]) for g in spec["groups"] if g.get("fidelity") == "low")
    lines = [f"{b['name']} ({b['id']})", f"  {st['place']}, {st['start']} for {st['days']} days (+{st.get('warmup_days', 3)} warm-up), {st['timezone']}",
             f"  {b['org']['name']}: {len(b['departments'])} departments: " + ", ".join(v["title"] for v in b["departments"].values()),
             f"  {len(spec['agents'])} tracked mailboxes, {n['M0'][1]} key actors at high fidelity, {lo} low-fidelity contacts, "
             f"{len(spec['organizations']) - 1} outside organizations",
             "  outside: " + ", ".join(f"{v['name']} ({v['n_orgs']})" for v in b["external_kinds"].values()),
             f"  facts: " + "; ".join(f"{c['id']}: {c['content']}" for c in b["claims"]),
             "  timeline:"] + [f"    {e['at']}  {e['id']} ({e.get('category', 'routine')}, severity {e.get('severity', 0.3)}): "
                               + "; ".join(c["content"] for c in e.get("claims", [])) for e in b.get("timeline") or []]
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.scenario.configurator")
    ap.add_argument("description", nargs="?", default=None)
    ap.add_argument("--from-brief", type=Path, default=None, help="start from a saved brief instead of a description")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--k", type=int, default=None, help="tracked mailboxes (overrides the description)")
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rounds", type=int, default=4)
    ap.add_argument("--llm-url", default="http://localhost:8000/v1/chat/completions")
    ap.add_argument("--llm-model", default="pkg-sim")
    add_staffing_args(ap)
    a = ap.parse_args(argv)
    if not a.description and not a.from_brief:
        ap.error("give a description or --from-brief")
    log = a.out.with_suffix(".configurator.jsonl")
    sseed = staffing_seed(a, build_seed=0)  # the world builds at seed 0; --seed seeds the LLM
    cfg = Configurator(a.llm_url, a.llm_model, log=log, seed=a.seed, max_rounds=a.max_rounds, staffing_seed=sseed)
    overrides = {"k": a.k, "days": a.days}
    brief = load_brief(a.from_brief) if a.from_brief else cfg.draft(a.description)
    brief, spec = cfg.settle(brief, overrides)
    while a.interactive:
        print("\n" + summary(brief, spec))
        try:
            msg = input("\nchange (or 'save', 'quit')> ").strip()
        except EOFError:
            msg = "save"
        if msg.lower() in ("", "save", "s", "ok", "y"):
            break
        if msg.lower() in ("quit", "q"):
            raise SystemExit("not saved")
        brief, spec = cfg.settle(cfg.revise(brief, msg), overrides)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".brief.json").write_text(json.dumps(brief, indent=1) + "\n")
    dump_spec(spec, a.out, f"# Generated by python -m simulator.scenario.configurator (model {a.llm_model}); "
                           f"brief: {a.out.with_suffix('.brief.json').name}. Rebuild: python -m "
                           f"simulator.scenario.builders.org_world {a.out.with_suffix('.brief.json')} --out {a.out}"
                           f"{rebuild_flags(sseed)}\n" + staffing_note(sseed))
    print(summary(brief, spec))
    print(json.dumps({"out": str(a.out), "brief": str(a.out.with_suffix(".brief.json")), "log": str(log),
                      "bytes": a.out.stat().st_size}))


if __name__ == "__main__":
    main()
