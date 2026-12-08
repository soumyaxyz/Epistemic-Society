"""Writer context: who is writing, to whom, in what situation (engine v14, `writer_context`).

Restores the original rendering contract: "the renderer receives the authorized speech act, claim identifiers,
permitted slot values, relationship context, and style controls". The engine still decides the act, recipients,
timing and authorized claims; the context only shapes how the act is worded. It adds no claim: the prompt keeps
the exact fact list and says the context is for tone, vocabulary and form only.

persona(sim, act)   snapshot at commit time (simulation listener), so a deferred render sees the situation the
                    message was written in:
  sender        name, title (role), organization, department, seniority (the institution position)
  recipients    each recipient's name and relation to the sender (manager, report, colleague, client, family,
                same organization, outside contact)
  work          what the sender is working on now (their own open obligations, society/goals.py)
  purpose       what this message does in the sender's work (the act's intent)
  situation     during the working day, an evening or weekend session, or at home
  style         the sender's personal communication style (society layer: personal archetype)

manner(sim, agent, chat)   a few lines on how this person writes. Decision 2 (2026-12-07): from authoritative
                    genre sources where verified (docs/evidence/voice.yaml); otherwise the fallback: the writer
                    model writes them once per person from the person's occupation, organization type, seniority
                    and personal style only (no events, no names of others), cached for the run and logged.
                    Interim rule for backend comparisons: a manner file (generate --manner-file, written once by
                    simulator/slots/manner_cache.py with one fixed model, tagged with model and date) supplies the
                    lines, so every backend writes for the same people. Scenario-builder integration comes later.
                    Evidence level E3. Enron-derived numeric voice cards are used only under the explicit
                    adaptation condition generation.writer_voice.source = enron_cards.
"""

from __future__ import annotations

from simulator.society import goals as GO

SENIORITY = {"leader": "senior leader", "manager": "manager", "nurse_lead": "unit lead", "trainee": "trainee",
             "physician": "attending clinician", "faculty": "faculty member", "admin": "administrative staff"}
PURPOSE = {
    "proc_deliver": "delivers a piece of recurring work the sender owes (a report or deliverable)",
    "proc_queue": "asks the person responsible for something the sender's work needs",
    "proc_escalate": "escalates a request that has gone unanswered, to the responsible person's supervisor",
    "proc_review": "asks for a review and approval of a document",
    "proc_distribute": "sends out a final, approved document",
    "proc_event_response": "responds to an outside event for the people who depend on the sender",
    "proc_agenda": "circulates a meeting agenda", "proc_minutes": "circulates meeting minutes",
    "deliver": "delivers what was asked for", "answer": "answers a question", "accept": "acknowledges a request",
    "social": "a personal note", "check_on": "checks on someone after news", "coordinate": "coordinates a response",
    "fyi": "passes on information", "inform": "passes on news", "question": "asks a question",
    "follow_up": "follows up on something still open", "continue": "continues a conversation",
    "reply": "replies in an ongoing conversation", "forward": "forwards a message",
}
PERSONAL = ("family", "friend")


def _org_name(sim, oid) -> str | None:
    o = (getattr(sim, "org_info", {}) or {}).get(oid)
    return (o or {}).get("name") if o else None


def _dept(p) -> str | None:
    d = p.department
    if not d:
        return None
    if p.org and d.startswith(p.org + "_"):
        d = d[len(p.org) + 1:]
    return d.replace("_", " ")


def relation(sim, sender: str, r: str) -> str:
    p = sim.profiles[sender]
    rel = p.relationships.get(r)
    if rel is not None:
        return {"report": "their direct report", "manager": "their manager"}.get(rel.type, rel.type)
    if p.manager == r:
        return "their manager"
    q = sim.profiles.get(r)
    if q is not None and q.manager == sender:
        return "their direct report"
    if r in sim.lists:
        return "a distribution list"
    if q is not None and q.org and q.org == p.org:
        return "same organization"
    return "outside contact"


def sender_fields(sim, agent: str) -> dict:
    """The fields of the person the manner prompt uses: occupation, organization, seniority, personal style."""
    p = sim.profiles[agent]
    pos = (getattr(sim, "placed", {}) or {}).get(agent, (None, None))[1]
    style = (p.society or {}).get("style")
    from simulator.society.styles import STYLES
    return {"title": p.role, "organization": _org_name(sim, p.org), "seniority": SENIORITY.get(pos or "", None),
            "style": (STYLES.get(style) or {}).get("why") if style else None}


def persona(sim, act) -> dict:
    p = sim.profiles[act.sender]
    t = act.t
    rt = sim.runtimes.get(act.sender)
    mode = rt.act_mode(t) if rt is not None else "working"
    home = act.channel == "direct" or all(
        (p.relationships.get(r) is not None and p.relationships[r].type in PERSONAL) for r in act.to)
    style = (p.society or {}).get("style")
    return {
        "name": p.name, **sender_fields(sim, act.sender), "department": _dept(p),
        "recipients": [(sim.names.get(r, r), relation(sim, act.sender, r)) for r in act.to],
        "work": GO.current_work(sim, act.sender, t) if not home else [],
        "purpose": PURPOSE.get((act.intent or "").split(":")[0]),
        "situation": "writing from home, to family or friends" if home else
                     ("during the working day" if mode == "working" else "outside working hours"),
        "style_id": style,
    }


def context_text(ps: dict, manner: str | None) -> str:
    who = ps["name"] + (f", {ps['title']}" if ps.get("title") else "")
    if ps.get("department"):
        who += f", {ps['department']}"
    if ps.get("organization"):
        who += f", {ps['organization']}"
    if ps.get("seniority"):
        who += f" ({ps['seniority']})"
    lines = [f"- Sender: {who}."]
    if ps.get("recipients"):
        lines.append("- Writing to: " + "; ".join(f"{n} ({r})" for n, r in ps["recipients"]) + ".")
    if ps.get("work"):
        lines.append("- Currently busy with: " + "; ".join(ps["work"]) + ".")
    if ps.get("purpose"):
        lines.append(f"- This message: {ps['purpose']}.")
    if ps.get("situation"):
        lines.append(f"- Situation: {ps['situation']}.")
    if ps.get("style"):
        lines.append(f"- Personal communication style: {ps['style']}.")
    if manner:
        lines.append(f"- How this person writes: {manner}")
    return ("\n\nAbout the sender and the situation. Use this only for tone, vocabulary, length and form; it adds "
            "no facts to state and must not be mentioned as news:\n" + "\n".join(lines))


def manner_prompt(ps: dict) -> str:
    occ = ps.get("title") or "employee"
    org = ps.get("organization") or "an organization"
    sen = f" ({ps['seniority']})" if ps.get("seniority") else ""
    sty = f" Their personal style: {ps['style']}." if ps.get("style") else ""
    return (f"In two or three sentences, describe how a {occ}{sen} at {org} typically writes work email: tone, "
            f"length, vocabulary of their occupation, greetings and sign-offs.{sty} Describe only writing habits; "
            "do not mention events, names, numbers or dates. Answer with the description only.")


MANNER_TAGS = ("model", "date", "scenario", "manners")


def load_manners(path) -> dict:
    """A manner file (simulator/slots/manner_cache.py): lines written once per person by one fixed model, tagged
    with that model and the date. manners[seed][agent] = {prompt, text}: the person's style is a per-seed draw."""
    import hashlib
    import json
    from pathlib import Path
    raw = Path(path).read_bytes()
    d = json.loads(raw)
    missing = [k for k in MANNER_TAGS if not d.get(k)]
    if missing:
        raise ValueError(f"{path}: manner file without {missing}")
    return {**d, "sha256": hashlib.sha256(raw).hexdigest(), "path": str(path)}


def manner(sim, agent: str, ps: dict, chat=None, url=None, model=None, seed: int = 0) -> str | None:
    """The person's manner lines: from the run's manner file when one is given (interim rule: one fixed model, the
    same file for every backend), else generated once per run by the writer model (E3 fallback); cached."""
    cache = sim.__dict__.setdefault("manners", {})
    if agent in cache:
        return cache[agent]
    text = None
    mf = sim.__dict__.get("manner_file")
    if mf is not None:
        prompt = manner_prompt(ps)
        row = (mf["manners"].get(str(seed)) or {}).get(agent) or {}
        ok = row.get("prompt") == prompt
        text = row.get("text") if ok else None
        sim.__dict__.setdefault("manner_log", []).append(
            {"agent": agent, "prompt": prompt, "text": text, "level": "E3", "source": "manner file",
             "model": mf["model"], "date": mf["date"], "sha256": mf["sha256"],
             "status": "ok" if ok else ("prompt mismatch" if row else "absent")})
    elif chat is not None:
        prompt = manner_prompt(ps)
        res = chat(url, model, prompt, 120, seed)
        text = " ".join((res.get("text") or "").split())[:400] or None
        sim.__dict__.setdefault("manner_log", []).append({"agent": agent, "prompt": prompt, "text": text,
                                                          "level": "E3", "source": "writer model fallback"})
    cache[agent] = text
    return text
