"""Realization: role x style -> one tendency vector per actor, and the runtime rules both executors share.

assign()   gives every person (tracked or not, any fidelity, family included) a role and a style and writes
           them on the scenario entry (`society`); the role of a family member or friend comes from the
           population model (roles.py), never from the relative's organization.
apply()    draws the context settings (an organization's archetype through its organization, department and
           person draws; a non-employer context per person), multiplies in the person's style draw, and hands
           the result to both executor adapters (org_archetypes.realize_full / realize_lofi). A low-fidelity
           person gets the full-agent realization too, so promotion keeps the same identity. Low-fidelity
           volume is renormalized to the total the archetype layer gives, so the fitted share of outside mail
           holds and the society layer redistributes it between people.
route()    channel of an outgoing message: email, or off-channel (`direct`: call, text, in person) with
           P = 1 - (1 - style offchannel) x (1 - era shift for that tie); both executors call it in send().
inbox_cross() the person's inbox tendencies (opening bulk-looking mail, looks into the Other folder): the
           role's side times the style draw, written on the entry (`society.inbox`) by assign().
handoff()  a request or question passed to someone the role allows (staff, colleague, family), else None.
on_event() news reaching a person may make them write to their contacts (style event_gain x severity).
fit()      v11 (switch channel_fit): the channel must be able to carry the act. requirements() reads what the
           act needs from the act itself; a channel that lacks a needed capability (CAPABILITIES) is excluded
           before any preference is sampled, whether the channel was drawn by route() or carried over from
           the parent of a reply. Feasibility is a property of the act and the channel, never of the
           institution or the person.
           Preference among feasible channels (switch channel_pref) keeps style and era and adds the
           recipient's proximity and the act's urgency (route()), plus the institution's channel policy
           (CHANNEL_POLICY), a reusable slot per context archetype whose values must come from evidence;
           every archetype is neutral until then.

Era. The profile's email rates are 2001 rates and already contain 2001 off-channel use, so the era enters as a
shift relative to 2001 (ERA_SHIFT): zero for a 2001 world; for 2026 the share of exchanges that leave email for
texting, messaging apps and workplace chat (Pew Research Center: texting and smartphone adoption, Mobile Fact
Sheet 2024; Microsoft Work Trend Index 2023 on chat and meetings) [E2 direction, E3 size]. Personal ties
(family, friend) moved further off email than work ties.
"""

from __future__ import annotations

import math
import random

import numpy as np

from simulator.scenario import org_archetypes as OA
from simulator.society import roles as R
from simulator.society import styles as S

PERSONAL_TIES = ("family", "friend")
# share of exchanges (beyond 2001) that go off email, by tie kind: (personal, work)
ERA_SHIFT = {2001: (0.0, 0.0), 2026: (0.6, 0.25)}
NO_ROUTE_INTENTS = {"scheduled", "periodic", "relay"}
EVENT_DELAY_MEDIAN_MIN = 45.0
DIRECT_LATENCY = 0.3  # off-channel messages are seen sooner than mail (E3)

# ---- v11 channel fit. What a channel can carry. `direct` is a call, a text or a word in person: it conveys
# what someone says, to one person or a few at once; it cannot hand over a written original (a forwarded
# message, a file, a work product) and it does not reach a larger group (that is a meeting, its own channel).
# Media synchronicity theory separates conveying information (documents, asynchronous, reprocessable) from
# converging on meaning (synchronous talk) (Dennis, Fuller & Valacich 2008, MIS Quarterly 32:575) [E2].
CAPABILITIES = {"email": frozenset({"document", "group", "verbal"}),
                "chat": frozenset({"document", "group", "verbal"}),
                "direct": frozenset({"verbal"})}
WRITTEN_CHANNELS = ("email", "chat")
DIRECT_MAX_RECIPIENTS = 3  # a call reaches one person, a word in person or a group text a few [E3]
DOCUMENT_CLAIM_KINDS = ("deliverable",)  # its author hands a work product over as the product itself
# acts that report on work rather than hand it over: the life loop records a status line ("X is on track") as a
# claim of kind deliverable (life.py status_update); a status line can be said, so it needs no document channel
REPORT_INTENTS = ("status_update",)
# ---- v11 channel preference (switch channel_pref), odds multipliers on going off-channel
# proximity: face-to-face contact falls steeply with distance (Allen 1977, Managing the Flow of Technology; Kraut
# et al. 2002, in Distributed Work) [E2 direction, E3 size]
PROX_SAME_DEPT = 2.0  # same organization and department: a word in person is at hand
PROX_OTHER_ORG = 0.5  # a work tie in another organization: no hallway, only a call or a text
# urgency: urgent coordination favors synchronous channels (Dennis et al. 2008) [E2 direction, E3 size];
# odds x exp(URGENCY_SLOPE x (importance - 0.5)), neutral at the default importance
URGENCY_SLOPE = 2.0
# institution's channel policy: context archetype -> odds multiplier on off-channel for work ties. Reusable
# across institutions; values only from evidence (none entered yet, so every institution is neutral).
CHANNEL_POLICY: dict[str, dict] = {}


def era_shift(year: int, override=None) -> tuple[float, float]:
    if override is not None:
        return float(override[0]), float(override[1])
    known = sorted(ERA_SHIFT)
    y = min(known, key=lambda k: abs(k - int(year)))
    return ERA_SHIFT[y]


def _tie_types(a: dict) -> list[str]:
    return [r.get("type") for r in a.get("relationships", []) or []]


def _match(sel: dict, a: dict, soc: dict) -> bool:
    if "ids" in sel and a["id"] not in sel["ids"]:
        return False
    if "relation" in sel and soc.get("relation") not in ([sel["relation"]] if isinstance(sel["relation"], str)
                                                         else sel["relation"]):
        return False
    if sel.get("kind") == "family" and soc.get("relation") is None:
        return False
    if sel.get("kind") == "org_member" and soc.get("relation") is not None:
        return False
    if "org" in sel and a.get("org") != sel["org"]:
        return False
    return True


def _role_named(name: str) -> dict:
    if name in R.NON_EMPLOYED:
        r = R.NON_EMPLOYED[name]
        return {"family": name, "context": r["context"], "handoff": tuple(r["handoff"]), "title": r["title"],
                "occupation": None, "accounts": ("personal_email", "phone")}
    if name in R.OCCUPATIONS:
        _, ctx, hand = R.OCCUPATIONS[name]
        return R.employed_role(ctx, R.OCCUPATION_TITLE[name][0], name, hand)
    raise ValueError(f"society override: unknown role {name!r}")


def assign(spec: dict, entries: list[tuple[dict, dict | None]], seed: int, *, roles_on: bool = True,
           styles_on: bool = True, override: list[dict] | None = None) -> dict:
    """Role and style for every person entry (in place: entry['society']). Returns counts for the record."""
    orgs = {o["id"]: o for o in spec.get("organizations", []) or []}
    by_id = {a["id"]: a for a, _ in entries}
    n_rel: dict[str, int] = {}
    counts: dict[str, dict[str, int]] = {"role": {}, "style": {}, "relation": {}}
    for a, g in entries:
        if (g or {}).get("kind") in ("list", "automated") or a.get("kind") in ("list", "automated"):
            continue
        rng = random.Random(f"{seed}:society:{a['id']}")
        oid = a.get("org") or (g or {}).get("org")
        soc: dict = {"relation": None, "anchor": None}
        if oid in orgs:
            soc["role"] = R.org_member_role(OA.archetype_of(orgs[oid]), a.get("role") or "staff")
        else:
            types = _tie_types(a)
            anchor = next((r["to"] for r in a.get("relationships", []) or [] if r.get("type") in PERSONAL_TIES),
                          None)
            k = n_rel.get(anchor, 0)
            n_rel[anchor] = k + 1
            relation = R.draw_relation(rng, "friend" if "friend" in types and "family" not in types else "family",
                                       first=(k == 0))
            anc = by_id.get(anchor) or {}
            anc_org = orgs.get(anc.get("org") or "")
            anc_occ = R.ARCHETYPE_OCCUPATION.get(OA.archetype_of(anc_org)) if anc_org else None
            soc.update(relation=relation, anchor=anchor, role=R.draw_role(rng, relation, anc_occ))
        style = S.pick(f"{seed}:style:{a['id']}", soc["role"]["family"]) if styles_on else "steady"
        for o in override or []:
            if _match(o.get("select") or {}, a, soc):
                if o.get("role"):
                    soc["role"] = _role_named(o["role"])
                if o.get("style"):
                    style = o["style"]
        soc["style"] = style
        soc["style_draw"] = S.draw(style, f"{seed}:style-draw:{a['id']}") if styles_on else dict(S.NEUTRAL)
        soc["inbox"] = inbox_cross(soc["role"], soc["style_draw"], role_on=roles_on or oid in orgs)
        soc["roles_on"] = roles_on
        soc["role"]["handoff"] = list(soc["role"]["handoff"])
        soc["role"]["accounts"] = list(soc["role"]["accounts"])
        a["society"] = soc
        for key, v in (("role", soc["role"]["family"] + ":" + soc["role"]["context"]), ("style", style),
                       ("relation", soc["relation"] or "org_member")):
            counts[key][v] = counts[key].get(v, 0) + 1
    return counts


def inbox_cross(role: dict, sty: dict, role_on: bool = True) -> dict:
    """One person's inbox tendencies: the role's side (roles.INBOX) times the person's style draw.
    bulk_open     P(opening a message that looks like bulk mail): style probability, role on the odds
    other_visits  multiplier on the base rate of looks into the Other folder (inbox.OTHER_VISITS_PER_DAY)"""
    odds, visits = R.inbox_effect(role.get("context")) if role_on else (1.0, 1.0)
    p = min(max(float(sty.get("bulk_open", S.BASE["bulk_open"])), 1e-4), 1 - 1e-4)
    o = p / (1.0 - p) * odds
    return {"bulk_open": round(o / (1.0 + o), 5),
            "other_visits": round(float(sty.get("other_visits", 1.0)) * visits, 5)}


def combine(ctx: dict, sty: dict) -> dict:
    """Context settings (organization or role) times the person's style draw."""
    s = dict(ctx)
    for d in ("volume", "reply", "latency", "forward", "cc", "reply_all", "continuation", "offhours"):
        s[d] = s[d] * sty[d]
    s["recipients"] = s["recipients"] + sty["recipients"]
    return s


def apply(spec: dict, humans: list[dict], lofi: list[dict], seed: int, *, reshape_activity: bool = False,
          lofi_shared: dict | None = None, threads: bool = False, lofi_traits=None) -> dict:
    """Context x style through both executors for every person (in place). Requires assign() first.
    lofi_traits(a) -> base full-agent traits for a low-fidelity person (for promotion), or None."""
    orgs = {o["id"]: o for o in spec.get("organizations", []) or []}
    arch, org_draw, dept_draw = {}, {}, {}
    for oid, o in orgs.items():
        arch[oid] = OA.archetype_of(o)
        org_draw[oid] = OA.draw(arch[oid], f"{seed}:org:{oid}")
    org_of = {a["id"]: a.get("org") for a in humans + lofi}

    def context(a: dict) -> dict | None:
        oid = a.get("org")
        if oid in orgs:  # exactly the archetype layer's organization -> department -> person draws
            base = org_draw[oid]
            d = a.get("department")
            if d:
                k = (oid, d)
                if k not in dept_draw:
                    dept_draw[k] = OA.draw(arch[oid], f"{seed}:dept:{oid}:{d}", OA.DEPT_SCALE, base)
                base = dept_draw[k]
            return OA.draw(arch[oid], f"{seed}:person:{a['id']}", OA.PERSON_SCALE, base)
        soc = a.get("society") or {}
        if not soc.get("roles_on", True) or not soc.get("role"):
            return None
        return OA.draw(soc["role"]["context"], f"{seed}:person:{a['id']}")

    def scale_external(a: dict, f: float) -> None:
        own = a.get("org")
        for r in a.get("relationships", []) or []:
            other = org_of.get(r.get("to"))
            if other and own and other != own and r.get("type") not in PERSONAL_TIES:
                r["weight"] = round(min(float(r.get("weight") or 0.4) * f, 1.0), 4)

    neutral = OA.ARCHETYPES["default"]["centre"]

    def settings(a: dict) -> tuple[dict, dict | None]:
        ctx = context(a)
        sty = (a.get("society") or {}).get("style_draw") or S.NEUTRAL
        return combine(ctx if ctx is not None else dict(neutral), sty), ctx

    record = {}
    for a in humans:
        if "society" not in a:
            continue
        s, ctx = settings(a)
        OA.realize_full(a, s, reshape_activity=reshape_activity, threads=threads)
        scale_external(a, s["external"])
        a["society"]["settings"] = {k: round(v, 4) for k, v in s.items()}
    # low fidelity: what the archetype layer alone would give in total, to renormalize the society's volume
    before = 0.0
    for a in lofi:
        r = (a.get("reactive") or {}).get("initiation_per_month")
        if r is None or "society" not in a:
            continue
        oid = a.get("org")
        f = context(a)["volume"] if oid in orgs else 1.0
        before += float(r) * f
    for a in lofi:
        if "society" not in a:
            continue
        s, ctx = settings(a)
        if lofi_traits is not None:  # the same person realized for the full executor (promotion)
            base = lofi_traits(a)
            if base is not None:
                a["traits"], a["weekly_rates"] = base["traits"], base["weekly_rates"]
                OA.realize_full(a, s, reshape_activity=False, threads=threads)
        OA.realize_lofi(a, s, lofi_shared=lofi_shared, threads=threads)
        scale_external(a, s["external"])
        a["society"]["settings"] = {k: round(v, 4) for k, v in s.items()}
    after = sum(float((a.get("reactive") or {}).get("initiation_per_month") or 0.0) for a in lofi if "society" in a)
    k = before / after if after > 0 else 1.0
    for a in lofi:
        r = a.get("reactive") or {}
        if "society" in a and r.get("initiation_per_month") is not None:
            r["initiation_per_month"] = round(float(r["initiation_per_month"]) * k, 4)
    record["lofi_volume_renorm"] = round(k, 5)
    wspec = (spec.get("generation") or {}).get("writing")
    for a in humans + lofi:  # writing form: the scenario's base form for the context, times the person's style
        soc = a.get("society")
        if soc is None:
            continue
        oid = a.get("org")
        w = writing_cross(wspec, arch.get(oid), oid if oid in orgs else None,
                          (soc.get("role") or {}).get("family"), soc.get("style_draw") or S.NEUTRAL)
        if w is not None:
            soc["writing"] = w
    record["organizations"] = {oid: {"archetype": arch[oid], **{x: round(v, 4) for x, v in org_draw[oid].items()}}
                               for oid in orgs}
    return record


WRITING_BASE = ("verbosity", "greeting", "signoff", "questions")


def writing_cross(w: dict | None, arch: str | None, oid: str | None, role_family: str | None,
                  sty: dict) -> dict | None:
    """One person's writing form: the scenario's base form (generation.writing.base: verbosity = words spent on
    given content, a multiplier on what an email's content and speech act need (slots/writer.email_form), greeting
    and signoff = probabilities, questions = follow-up questions per message),
    shifted for the person's organization archetype, organization and role family (writing.by_archetype,
    by_org, by_role: multipliers; on the odds for greeting and signoff), times the person's style draw
    (styles.WRITING). Every value comes from the scenario or the person's draw; None when the scenario sets
    no writing form (the writers then have no person-level form to follow)."""
    if not w or not w.get("base"):
        return None
    base = w["base"]
    missing = [d for d in WRITING_BASE if d not in base]
    if missing:
        raise ValueError(f"generation.writing.base lacks {missing}")
    m = {d: float(sty.get(d, 1.0)) for d in WRITING_BASE}
    for table, key in (("by_archetype", arch), ("by_org", oid), ("by_role", role_family)):
        for d, v in ((w.get(table) or {}).get(key) or {}).items():
            if d not in m:
                raise ValueError(f"generation.writing.{table}.{key}: unknown dimension {d!r}")
            m[d] *= float(v)

    def odds(p: float, f: float) -> float:
        p = min(max(float(p), 1e-4), 1 - 1e-4)
        o = p / (1 - p) * f
        return o / (1 + o)

    return {"verbosity": round(float(base["verbosity"]) * m["verbosity"], 3),
            "greeting": round(odds(base["greeting"], m["greeting"]), 4),
            "signoff": round(odds(base["signoff"], m["signoff"]), 4),
            "questions": round(float(base["questions"]) * m["questions"], 3)}


# ------------------------------------------------------------------ runtime (both executors)
def tendencies(sim, agent_id: str) -> dict | None:
    p = sim.profiles.get(agent_id)
    soc = getattr(p, "society", None) if p is not None else None
    return soc


def _rng(sim, agent_id: str) -> random.Random:
    rs = sim.__dict__.setdefault("_conduct_rng", {})
    if agent_id not in rs:
        rs[agent_id] = random.Random(f"{sim.run_seed}:conduct:{agent_id}")
    return rs[agent_id]


def requirements(sim, agent_id: str, recipients, intent: str | None = None, claims=(),
                 forward_of: str | None = None) -> frozenset:
    """What the act needs from its channel, read from the act alone.
    document  it passes on a written original (a forward of an email or chat message) or hands over the
              sender's own work product (a claim of a DOCUMENT_CLAIM_KINDS kind the sender originated);
              saying that something exists or is ready is verbal, and so is retelling something heard by voice
              and a handoff (it passes the request on, which a word can do)
    group     it addresses more than DIRECT_MAX_RECIPIENTS people
    verbal    always (any channel can say something)"""
    need = {"verbal"}
    if forward_of is not None and intent != "handoff":
        parent = sim.acts.get(forward_of)
        if parent is None or parent.channel in WRITTEN_CHANNELS:
            need.add("document")
    for c in (claims if intent not in REPORT_INTENTS else ()):
        cl = sim.world.claims.get(c)
        if (cl is not None and getattr(cl, "kind", None) in DOCUMENT_CLAIM_KINDS
                and getattr(cl, "origin_agent", None) == agent_id):
            need.add("document")
            break
    if len([r for r in recipients if r != agent_id]) > DIRECT_MAX_RECIPIENTS:
        need.add("group")
    return frozenset(need)


def feasible(channel: str, need) -> bool:
    caps = CAPABILITIES.get(channel)
    return caps is None or set(need) <= caps


def _log_fit(sim, intent, outcome: str) -> None:
    log = sim.__dict__.setdefault("channel_fit_log", {})
    k = f"{intent}|{outcome}"
    log[k] = log.get(k, 0) + 1


def fit(sim, agent_id: str, channel: str, recipients, intent: str | None = None, claims=(),
        forward_of: str | None = None) -> str:
    """The channel a requested channel becomes once the act's requirements are checked (switch channel_fit):
    unchanged when it can carry the act, else email, which carries everything."""
    if "channel_fit" not in getattr(sim, "behavior", ()) or channel == "email":
        return channel
    if feasible(channel, requirements(sim, agent_id, recipients, intent, claims, forward_of)):
        return channel
    _log_fit(sim, intent, f"{channel}->email")
    return "email"


def _preference(sim, agent_id: str, p, rec, soc: dict, personal: bool, importance: float) -> float:
    """Odds multiplier on going off-channel (switch channel_pref): proximity, urgency, institution."""
    k = math.exp(URGENCY_SLOPE * (float(importance) - 0.5))
    if not personal:
        own_org, own_dept = getattr(p, "org", None), getattr(p, "department", None)
        prox = []
        for r in rec:
            q = sim.profiles.get(r)
            if q is None or own_org is None or q.org != own_org:
                prox.append(PROX_OTHER_ORG)
            elif own_dept is not None and q.department == own_dept:
                prox.append(PROX_SAME_DEPT)
            else:
                prox.append(1.0)
        k *= min(prox) if prox else 1.0  # the least reachable recipient decides
        pol = CHANNEL_POLICY.get(((soc.get("role") or {}).get("context")) or "", {})
        k *= float(pol.get("offchannel_odds", 1.0))
    return k


def route(sim, agent_id: str, recipients, intent: str | None = None, *, claims=(),
          forward_of: str | None = None, importance: float = 0.5) -> str:
    """'direct' (off-channel) or 'email' for a message agent_id is about to send by email."""
    if ("offchannel" not in getattr(sim, "behavior", ()) or "direct" not in sim.channels or intent in NO_ROUTE_INTENTS
            or (intent or "").startswith("proc_")):  # a process step's medium is the institution's (v11)
        return "email"
    soc = tendencies(sim, agent_id)
    if not soc:
        return "email"
    rec = [r for r in recipients if r != agent_id]
    if not rec or any(r in sim.lists or r not in sim.profiles or r not in sim.phone_book[agent_id] for r in rec):
        return "email"
    p = sim.profiles[agent_id]
    personal = all((p.relationships.get(r) is not None and p.relationships[r].type in PERSONAL_TIES) for r in rec)
    shift = sim.__dict__.get("era_shift", (0.0, 0.0))[0 if personal else 1]
    off = float(soc["style_draw"].get("offchannel", 0.0))
    q = 1.0 - (1.0 - off) * (1.0 - shift)
    behavior = getattr(sim, "behavior", ())
    if "channel_pref" in behavior and 0.0 < q < 1.0:
        o = q / (1.0 - q) * _preference(sim, agent_id, p, rec, soc, personal, importance)
        q = o / (1.0 + o)
    u = _rng(sim, agent_id).random()  # drawn exactly where v10 draws it: matched seeds share random numbers
    if u >= q:
        return "email"
    if "channel_fit" in behavior and not feasible("direct", requirements(sim, agent_id, rec, intent, claims,
                                                                        forward_of)):
        _log_fit(sim, intent, "route_excluded")
        return "email"
    return "direct"


def handoff(sim, agent_id: str, act) -> str | None:
    """Someone agent_id hands this request or question to, or None (handle it yourself)."""
    if "handoff" not in getattr(sim, "behavior", ()):
        return None
    soc = tendencies(sim, agent_id)
    if not soc or _rng(sim, agent_id).random() >= float(soc["style_draw"].get("handoff", 0.0)):
        return None
    p = sim.profiles[agent_id]
    allowed = set(soc["role"].get("handoff") or ())
    seen = {act.sender, *act.to, *act.cc, agent_id}
    pool = [(o, r.tie()) for o, r in sorted(p.relationships.items())
            if r.type in allowed and o not in seen and o in sim.mailboxes and o not in sim.lists
            and sim.actor_types.get(o, "human") == "human"]
    if not pool:
        return None
    names, w = zip(*pool)
    return _rng(sim, agent_id).choices(names, [max(x, 1e-3) for x in w])[0]


def on_event(sim, agent_id: str, event_id: str, claims, severity: float) -> None:
    """News reached agent_id: with P = event_gain x severity they write to one or two contacts about it."""
    if "event_mail" not in getattr(sim, "behavior", ()):
        return
    soc = tendencies(sim, agent_id)
    if not soc:
        return
    rng = random.Random(f"{sim.run_seed}:eventmail:{event_id}:{agent_id}")
    g = float(soc["style_draw"].get("event_gain", 0.0))
    if rng.random() >= min(g * max(severity, 0.0), 0.9):
        return
    p = sim.profiles[agent_id]
    pool = [(o, r.tie()) for o, r in sorted(p.relationships.items())
            if o in sim.mailboxes and o not in sim.lists and sim.actor_types.get(o, "human") == "human"]
    if not pool:
        return
    names, w = zip(*pool)
    k = 1 + (rng.random() < 0.3)
    to = []
    for _ in range(min(k, len(names))):
        x = rng.choices(names, [max(v, 1e-3) for v in w])[0]
        if x not in to:
            to.append(x)
    delay = EVENT_DELAY_MEDIAN_MIN * math.exp(0.8 * rng.gauss(0, 1))

    def go():
        ex = sim.runtimes.get(agent_id)
        if ex is None:
            lo = sim.lofi.get(agent_id)
            if lo is None or lo.promoted_at is not None:
                return
            ex = lo
        t = sim.env.now
        from simulator.institutions import duties as _DU
        busy = _DU.busy_until(sim, agent_id, t)
        if busy is not None:  # on a duty (shift, meeting): written when it ends
            sim.at(_DU.resume_at(sim, agent_id, busy, "event_mail"), go)
            return
        known = tuple(c for c in claims if sim.ledger.knows(agent_id, c, t))
        if known:
            c0 = sim.world.claims[known[0]]
            ex.send(to, "inform", claims=known, topics=tuple(c0.topics), category=c0.category, intent="event_mail")
    sim.at(sim.env.now + delay, go)


__all__ = ["assign", "apply", "combine", "inbox_cross", "route", "fit", "requirements", "feasible", "handoff",
           "on_event", "era_shift", "ERA_SHIFT", "CAPABILITIES", "CHANNEL_POLICY"]
_ = np
