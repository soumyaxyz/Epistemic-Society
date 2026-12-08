"""Process engine: institution configurations, positions, membership, media, installation, process log.

Configuration (configs/<archetype>.yaml, one per context archetype of org_archetypes.py):
  positions   ordered title rules -> position class
  media       the medium of each kind of step:
                calendar   email (invitations, responses and cancellations arrive as mail) or workspace
                minutes, agenda, report_back   email | workspace | direct | none
              `workspace` is any unobserved written medium (shared drive, record system, course system, chat):
              recipients acquire what they open there, nothing reaches a mailbox
  read_workspace   P(a recipient opens a workspace item)
  processes   process instances by type (meetings.py: meeting_series; rota.py: rota; oncall.py: on_call)

Membership selectors (any process part):
  positions: [..] | any       position classes
  title: regex                on the person's title (role)
  tracked: true               tracked people only
  n: k                        at most k people (seeded draw), e.g. one chair
Scope of an instance: department (one instance per department of each organization of the archetype) or
organization.

Nothing here names an institution: a hospital and a university differ only through their configuration
files, and the configuration records the evidence for each value (docs/evidence/processes.yaml).
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import yaml

from simulator.channels.background import _Channel

CONFIGS = Path(__file__).resolve().parent / "configs"
PROCESS_INTENT_PREFIX = "proc_"
# calendar items: the process decides every response (participation.py), so the generic responders of both
# executors neither answer nor continue them (a calendar invitation is not a conversation opener)
CALENDAR_INTENTS = frozenset({"proc_invite", "proc_accept", "proc_decline", "proc_delegate", "proc_cancel"})


# ------------------------------------------------------------------ configuration
def load_config(archetype: str) -> dict | None:
    p = CONFIGS / f"{archetype}.yaml"
    if not p.exists():
        return None
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def position_of(title: str | None, rules: list[dict]) -> str:
    t = (title or "").lower()
    for r in rules:
        if re.search(r["title"], t):
            return r["position"]
    return "unassigned"


# ------------------------------------------------------------------ people
def executor(sim, agent_id: str):
    """The agent's executor (full runtime, else an unpromoted low-fidelity agent), or None."""
    rt = sim.runtimes.get(agent_id)
    if rt is not None:
        return rt
    lo = sim.lofi.get(agent_id)
    if lo is not None and lo.promoted_at is None:
        return lo
    return None


def mode_at(sim, agent_id: str, t: float) -> str:
    p = sim.profiles.get(agent_id)
    return p.schedule.mode(sim.calendar, t) if p is not None else "unavailable"


def send(sim, agent_id: str, to, speech_act: str, *, medium: str = "email", **kw):
    """One process act through the agent's own executor. medium: email | workspace | direct | meeting | handoff."""
    ex = executor(sim, agent_id)
    to = [r for r in to if r != agent_id and r in sim.mailboxes]
    if ex is None or not to or medium == "none":
        return None
    if medium == "direct" and "direct" not in sim.channels:
        medium = "email"
    kw.setdefault("intent", PROCESS_INTENT_PREFIX + speech_act)
    if getattr(ex, "fidelity", "high") == "low":  # the low-fidelity executor carries no meeting payload
        kw.pop("meeting", None)
        kw.pop("importance", None)
    out = ex.send(to, speech_act, channel=medium, **kw)
    if out is None and medium == "direct":  # no phone contact: the person writes instead
        out = ex.send(to, speech_act, channel="email", **kw)
    return out


def select(sim, members: list[str], sel: dict | None, positions: dict[str, str], key: str) -> list[str]:
    sel = sel or {}
    out = list(members)
    ps = sel.get("positions", "any")
    if ps != "any":
        out = [a for a in out if positions.get(a) in ps]
    if sel.get("title"):
        rx = re.compile(sel["title"])
        out = [a for a in out if rx.search((sim.profiles[a].role or "").lower())]
    if sel.get("tracked"):
        out = [a for a in out if sim.profiles[a].tracked]
    out.sort()
    n = sel.get("n")
    if n is not None and len(out) > n:
        out = random.Random(key).sample(out, int(n))
        out.sort()
    return out


# ------------------------------------------------------------------ unobserved written medium
class WorkspaceChannel(_Channel):
    """An unobserved written medium (shared drive, record system, course system, chat): a recipient acquires
    the item's full content when they open it (P = the institution's read_workspace), after a lag; nothing
    reaches a mailbox and nothing obligates."""

    name = "workspace"

    def __init__(self, meaning=None, median_lag_min: float = 240.0) -> None:
        super().__init__(meaning)
        self.median_lag_min = median_lag_min
        self.read_p: dict[str, float] = {}  # agent -> P(open)

    def transmit(self, sim, act) -> None:
        import math
        rng = random.Random(f"{sim.run_seed}:workspace:{act.act_id}")
        # v14 work_processes: assigned work in a record system (a consult or order routed to the handler) is
        # seen in the handler's work list and obligates like a request; everything else in the workspace informs
        assigned = "work_processes" in getattr(sim, "behavior", ()) and getattr(act, "intent", None) in (
            "proc_queue", "proc_review")
        for r in act.recipients:
            if not (assigned and r in act.to) and rng.random() >= self.read_p.get(r, 0.5):
                continue
            lag = self.median_lag_min * math.exp(rng.gauss(0, 1))
            sim.at(act.t + lag, lambda r=r: r in sim.profiles and self.receive(sim, r, act, role="to",
                                                                              obligate=assigned and r in act.to))


# ------------------------------------------------------------------ installation
def log(sim, **row) -> None:
    sim.__dict__.setdefault("process_log", []).append(row)


def install(sim, spec: dict, start: float, end: float) -> dict:
    """Instantiate every configured process for every organization (switch `processes`)."""
    from simulator.institutions import meetings as M
    from simulator.institutions import rota as RT
    from simulator.scenario import org_archetypes as OA
    from simulator.scenario.schema import all_agent_entries
    orgs = {o["id"]: o for o in spec.get("organizations", []) or []}
    if "workspace" not in sim.channels:
        sim.channels["workspace"] = WorkspaceChannel()
    members: dict[str, list[str]] = {}
    given: dict[str, str] = {}  # positions the staffing model wrote (staffing.py)
    for a, g in all_agent_entries(spec):
        if a.get("position"):
            given[a["id"]] = a["position"]
        oid = a.get("org") or (g or {}).get("org")
        if oid in orgs and a["id"] in sim.profiles and sim.actor_types.get(a["id"], "human") == "human" \
                and a["id"] not in sim.lists:
            members.setdefault(oid, []).append(a["id"])
    record = {"organizations": {}}
    placed: dict[str, tuple] = {}  # agent -> (organization archetype, position), for the workload planner
    for oid, o in orgs.items():
        arch = OA.archetype_of(o)
        cfg = load_config(arch)
        if cfg is None or not members.get(oid):
            continue
        rules = cfg.get("positions") or []
        pos = {a: given.get(a) or position_of(sim.profiles[a].role, rules) for a in members[oid]}
        placed.update({a: (arch, p) for a, p in pos.items()})
        ws = sim.channels["workspace"]
        for a in members[oid]:
            ws.read_p[a] = float(cfg.get("read_workspace", 0.5))
        depts = {d["id"]: d.get("name", d["id"]) for d in o.get("departments", []) or [] if isinstance(d, dict)}
        n = 0
        procs = cfg.get("processes") or []
        for proc in [p for p in procs if p.get("type") == "rota"]:  # shifts first: meetings read them
            n += RT.install_rota(sim, cfg, proc, oid, members[oid], pos, start, end, depts, o.get("domain"))
        for proc in procs:
            if proc.get("type") == "meeting_series":
                n += M.install_series(sim, cfg, proc, oid, members[oid], pos, start, end, depts, o.get("domain"))
        if "working_time" in getattr(sim, "behavior", ()):
            from simulator.institutions import oncall as OC
            for proc in [p for p in procs if p.get("type") == "on_call"]:
                n += OC.install_oncall(sim, cfg, proc, oid, members[oid], pos, start, end, depts)
        if "work_processes" in getattr(sim, "behavior", ()):  # v14: cycles, queues, circulation, event responses
            from simulator.institutions import work as W
            n += W.install(sim, cfg, oid, members[oid], pos, start, end, depts, spec.get("calendars") or {},
                           o.get("domain"))
        record["organizations"][oid] = {"archetype": arch, "instances": n,
                                        "positions": dict(sorted(_count(pos.values()).items()))}
    sim.__dict__["process_record"] = record
    sim.__dict__["placed"] = placed  # agent -> (organization archetype, position): who works in a configured institution
    if "workload" in getattr(sim, "behavior", ()):
        from simulator.society import workload as WL
        record["workload"] = WL.install(sim, spec, start, end, placed)
    return record


def _count(xs) -> dict:
    out: dict = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out
