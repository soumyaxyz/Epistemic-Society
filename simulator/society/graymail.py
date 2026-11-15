"""Graymail: legitimate automated mail a person signed up for or set off, which they mostly do not want.

Bulk and transactional senders are organizations in the society (automated identities, simulator/engine/
automated.py): the person's employer's own systems (IT, HR, the EHR or learning platform, facilities), the
professional world of their role (societies, journals, calls for papers, vendor and trade newsletters) and the
services they use. Three kinds of stream:
  campaign      one source writes to all its subscribers at once (newsletters, announcements, promotions)
  notification  per-person system notices at random times (account, platform, system alerts)
  digest        one fixed time per weekday (daily summaries)
A person's subscriptions follow their role (which sources exist for that kind of work) and their own sign-up
habit (style dimension `subscriptions`, drawn per person). Only accounts that exist get mail: the tracked
mailboxes are work accounts, so work graymail lands there; personal-account graymail of family members is
specified (rate on the entry) but not materialized, because nothing in the observed society reads it.

Rates (messages per work account per weekday, summed over the person's streams)
  2001: BASE_2001 = 0.5. Measured on Enron B (D_G-train, Feb-Apr 2001): mail from one-way senders (5+ messages
        into custodian mailboxes, never written to by a custodian) is 15% of what custodians kept, about 0.2 per
        custodian-day after their deletions; people delete bulk mail first, so the delivered rate is higher
        [E1 anchor, E3 for the deletion correction].
  2026: x ERA_GROWTH[2026] = 8. Business users received about 120 messages a day by 2015 (Radicati Group, Email
        Statistics Report 2015-2019) against tens a day around 2001, and a growing share of it is automated
        (Microsoft's 2011 Hotmail "graymail" estimate: most inbox mail is newsletters, offers and notifications)
        [E2 direction, E3 size].
  role: ROLE_LOAD per context archetype (academics: journals, calls for papers, listservs; hospitals: system
        notices and pharma or vendor mail) [E3].

Senders write by template (GraymailWriter: a subject bank per source, the system's notice line, a footer with
unsubscribe and preference links; campaigns and digests carry List-Unsubscribe and Precedence: bulk headers), from
role-typical addresses (noreply@, news@, alerts@, cfp@, ...). Nothing marks a message as graymail for the reader:
the recipient judges it from what the inbox shows (simulator/society/inbox.py) and may be wrong. Calendar notices
are caused by the meetings a person is in (a reminder 15 minutes before each standing meeting); the other
notification streams stand for activity the world does not model and arrive at random times.
"""

from __future__ import annotations

import math
import random

from simulator.engine.automated import AutomatedIdentity
from simulator.engine.acts import SemanticAct

BASE_2001 = 0.5
ERA_GROWTH = {2001: 1.0, 2026: 8.0}
ROLE_LOAD = {"university": 1.5, "hospital": 1.2, "energy_trading": 1.0, "government": 0.9, "default": 1.0,
             "school": 1.0, "tech_software": 1.3}
SUBS_SD = 0.5  # log-scale spread of a person's sign-up habit
# source kinds per context: (name pattern, kind, share of the person's graymail, local hour or None)
SOURCES = {
    "common": [("{org} IT service desk", "notification", 0.15, None),
               ("{org} HR and benefits", "campaign", 0.08, 10.0),
               ("{org} announcements", "campaign", 0.10, 9.0),
               ("calendar and document notifications", "notification", 0.17, None),
               ("vendor newsletter", "campaign", 0.10, 7.0),
               ("trade news digest", "digest", 0.10, 6.0)],
    "university": [("journal table-of-contents alerts", "campaign", 0.10, 3.0),
                   ("calls for papers", "campaign", 0.10, 11.0),
                   ("learning platform notifications", "notification", 0.10, None)],
    "hospital": [("EHR in-basket mirror", "notification", 0.15, None),
                 ("pharmacy and vendor bulletins", "campaign", 0.08, 8.0),
                 ("medical society news", "campaign", 0.07, 7.0)],
    "energy_trading": [("market data alerts", "notification", 0.15, None),
                       ("exchange notices", "campaign", 0.15, 6.5)],
}


# source name -> sender address local part and subject bank ({org} {n} {date} {month} {topic})
LOCAL = {"it service desk": "servicedesk", "hr and benefits": "hr-benefits", "announcements": "announcements",
         "calendar and document notifications": "notifications", "vendor newsletter": "news",
         "trade news digest": "digest", "journal table-of-contents alerts": "toc-alerts", "calls for papers": "cfp",
         "learning platform notifications": "noreply", "ehr in-basket mirror": "noreply-ehr",
         "pharmacy and vendor bulletins": "bulletins", "medical society news": "news",
         "market data alerts": "alerts", "exchange notices": "exchangeinfo"}
SUBJECTS = {
    "it service desk": ["Your ticket #{n} has been updated", "Scheduled maintenance on {date}",
                        "Password expiry notice", "Security reminder: report suspicious email"],
    "hr and benefits": ["Open enrollment closes soon", "Benefits update for {month}",
                        "Reminder: complete your annual compliance training", "Your pay statement is available"],
    "announcements": ["{org} News: week of {date}", "A message from leadership", "Facilities update for {date}",
                      "This week at {org}"],
    "calendar and document notifications": ["Reminder: {topic} in 15 minutes", "A document was shared with you",
                                            "New comment on a shared document", "Updated invitation: {topic}"],
    "vendor newsletter": ["What's new this {month}", "Webinar: best practices for {topic}",
                          "Save 20% on your renewal", "Customer spotlight and product news"],
    "trade news digest": ["Daily briefing: {date}", "Top stories today", "The morning digest, {date}"],
    "journal table-of-contents alerts": ["New issue alert: Vol. {n}", "Table of contents for {month}",
                                         "Articles now available online"],
    "calls for papers": ["Call for papers: {topic} workshop", "Deadline extended: submissions due {date}",
                         "Call for participation: {month} symposium"],
    "learning platform notifications": ["New submission in your course", "Announcement posted in your course",
                                        "Grades are due {date}"],
    "ehr in-basket mirror": ["You have {n} new in-basket messages", "A result notification is available",
                             "Reminder: unsigned notes pending"],
    "pharmacy and vendor bulletins": ["Drug shortage bulletin {date}", "Formulary update for {month}",
                                      "Product recall notice"],
    "medical society news": ["{month} member news", "CME opportunities this month", "Register for the annual meeting"],
    "market data alerts": ["Price alert: {topic}", "Daily settlement summary {date}", "Volatility alert"],
    "exchange notices": ["Exchange notice: margin changes effective {date}", "Trading hours update",
                         "Notice to members no. {n}"],
}
FOOTER = ("\n--\nYou are receiving this because you have an account or subscription with {name}.\n"
          "Unsubscribe | Manage email preferences | Privacy\n")


def _kind_key(name: str) -> str:
    n = name.lower()
    for k in LOCAL:
        if n.endswith(k):
            return k
    return "announcements"


class GraymailWriter:
    """Template writer of one sender organization: a realistic subject and frame around the system's notice."""

    name = "template"
    wants_voice = False
    wants_examples = False
    voice_humans_only = True

    def __init__(self, src: dict, org_name: str) -> None:
        from simulator.slots.writer import TemplateWriter
        self.base, self.src, self.org = TemplateWriter(), src, org_name
        self.key = _kind_key(src["name"])

    def render(self, ctx):
        import random as _r
        from simulator.slots.writer import Rendered
        r = self.base.render(ctx)
        rng = _r.Random(f"gm-writer:{ctx.act.act_id}")
        when = ctx.when(ctx.act.t)
        fill = {"org": self.org, "n": rng.randint(2, 980), "date": when.split(",")[0] if when else "",
                "month": when.split()[0] if when else "", "topic": (ctx.act.topics[0] if ctx.act.topics else
                                                                   rng.choice(["scheduling", "operations",
                                                                               "quality", "safety"])).replace("_", " ")}
        notice = next(iter(ctx.claim_text.values()), "") if ctx.claim_text else ""
        subject = notice or rng.choice(SUBJECTS[self.key]).format(**fill)
        body = (f"{self.src['name'].format(org=self.org)}\n\n" + r.body.strip() + "\n" +
                FOOTER.format(name=self.src["name"].format(org=self.org)))
        head = {"Auto-Submitted": "auto-generated"}
        if self.src["kind"] in ("campaign", "digest"):
            head.update({"List-Unsubscribe": f"<mailto:unsubscribe@{self.src['id'][:20]}.example>",
                         "Precedence": "bulk"})
        return Rendered(subject=subject, body=body, writer="template", meta={**(r.meta or {}), "headers": head})


def era_growth(year: int) -> float:
    return ERA_GROWTH[min(ERA_GROWTH, key=lambda k: abs(k - int(year)))]


def plan(spec: dict, seed: int, year: int) -> dict:
    """Subscriptions for every person entry (written on entry['society']['graymail']); returns the sources."""
    from simulator.scenario.schema import all_agent_entries
    from simulator.scenario import org_archetypes as OA
    orgs = {o["id"]: o for o in spec.get("organizations", []) or []}
    g = era_growth(year)
    sources: dict[str, dict] = {}
    for a, grp in all_agent_entries(spec):
        soc = a.get("society")
        if not soc:
            continue
        role = soc["role"]
        oid = a.get("org") or (grp or {}).get("org")
        rng = random.Random(f"{seed}:graymail:{a['id']}")
        habit = math.exp(SUBS_SD * rng.gauss(0, 1) - 0.5 * SUBS_SD ** 2)
        ctx = role["context"]
        rate = BASE_2001 * g * ROLE_LOAD.get(ctx, 1.0) * habit
        work = "work_email" in role.get("accounts", ()) and oid in orgs
        soc["graymail"] = {"rate_per_weekday": round(rate, 4), "account": "work" if work else "personal",
                           "materialized": bool(work), "streams": []}
        if not work:
            continue
        arch = OA.archetype_of(orgs[oid])
        org_name = orgs[oid].get("name") or oid
        kinds = SOURCES["common"] + SOURCES.get(arch, [])
        tot = sum(k[2] for k in kinds)
        for name, kind, share, hour in kinds:
            sid = "gm_" + (oid + "_" if "{org}" in name else arch + "_") + \
                  "".join(ch if ch.isalnum() else "_" for ch in name.replace("{org} ", "").lower())[:30]
            src = sources.setdefault(sid, {"id": sid, "name": name.format(org=org_name), "kind": kind,
                                           "hour": hour, "subscribers": {}, "org": oid if "{org}" in name else None})
            src["subscribers"][a["id"]] = round(rate * share / tot, 5)
            soc["graymail"]["streams"].append(sid)
    return sources


class GraymailSource(AutomatedIdentity):
    """One sender organization's stream to its subscribers."""

    def start(self, src: dict, start: float, end: float, tz: str) -> None:
        sim, cal = self.sim, self.sim.calendar
        self.tz = tz
        rng = random.Random(f"{sim.run_seed}:gm:{self.id}")
        subs = {k: v for k, v in sorted(src["subscribers"].items()) if k in sim.mailboxes}
        if not subs:
            return
        sim.address_book[self.id].update(subs)
        days = int((end - start) // 1440) + 2
        day0 = cal.local(start, tz).replace(hour=0, minute=0, second=0, microsecond=0)
        from datetime import timedelta
        for d in range(days):
            day = day0 + timedelta(days=d)
            wk = day.weekday() < 5
            if src["kind"] == "notification":
                for aid, rate in subs.items():  # per person, through the waking day
                    lam = rate * (1.0 if wk else 0.35)
                    n = _poisson(rng, lam)
                    for _ in range(n):
                        h = min(max(rng.gauss(13.0, 4.0), 0.0), 23.9)
                        self._at(cal.minutes(day.replace(hour=int(h), minute=int(h % 1 * 60))), [aid], start, end,
                                 src, "notification")
            else:
                # a campaign or digest reaches every subscriber at once; its frequency is the subscribers' mean rate
                mean = sum(subs.values()) / len(subs)
                p = mean * (1.0 if wk else (0.2 if src["kind"] == "campaign" else 0.0))
                if src["kind"] == "digest":
                    hit = wk and rng.random() < min(p, 1.0)
                else:
                    hit = rng.random() < min(p, 1.0)
                if hit:
                    h = float(src["hour"] if src["hour"] is not None else 9.0) + rng.uniform(0, 0.5)
                    self._at(cal.minutes(day.replace(hour=int(h), minute=int(h % 1 * 60))), list(subs), start, end,
                             src, src["kind"])

    def _at(self, t: float, to: list[str], start: float, end: float, src: dict, kind: str) -> None:
        if not (start <= t < end):
            return
        sim = self.sim
        tz = self.tz

        def go():
            rng = random.Random(f"{sim.run_seed}:gm-notice:{self.id}:{self.sent}:{sim.env.now:.1f}")
            local = sim.calendar.local(sim.env.now, tz)
            org = src.get("org_name") or "your organization"
            fill = {"org": org, "n": rng.randint(2, 980), "date": local.strftime("%b %d"),
                    "month": local.strftime("%B"), "topic": rng.choice(["scheduling", "operations", "quality",
                                                                        "safety", "staffing", "budget"])}
            if src.get("topic"):
                fill["topic"] = src["topic"]
            line = rng.choice(SUBJECTS[_kind_key(src["name"])]).format(**fill)
            cid = sim.originate(self.id, line, kind="notice", topics=(), category="routine")
            for r in to:  # bulk mail is addressed to each subscriber separately
                act = SemanticAct(act_id=sim.nid("act", self.id), sender=self.id, to=(r,), speech_act="inform",
                                  claims=(cid,), category="routine", intent=f"graymail_{kind}")
                if sim.submit(act) is not None:
                    self.sent += 1
        sim.at(t, go)


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1


def install(sim, spec: dict, sources: dict, start: float, end: float, tz: str, domain_of) -> dict:
    """Create the sender organizations and their streams. Returns counts."""
    out = {}
    orgs = {o["id"]: o for o in spec.get("organizations", []) or []}
    sim.__dict__.setdefault("address_local", {})
    cal_of: dict[str, list] = {}
    for sid, src in sorted(sources.items()):
        org_name = (orgs.get(src.get("org") or "") or {}).get("name") or "your organization"
        src["org_name"] = org_name
        g = GraymailSource(sim, sid, src["name"].format(org=org_name), domain=domain_of(src))
        sim.writers[sid] = GraymailWriter(src, org_name)
        sim.address_local[sid] = LOCAL[_kind_key(src["name"])]
        g.start(src, start, end, tz)
        out[sid] = len(src["subscribers"])
        if _kind_key(src["name"]) == "calendar and document notifications":
            for a in src["subscribers"]:
                cal_of.setdefault(a, []).append((g, src))
    if cal_of:
        def meeting_notices(m) -> None:  # the calendar system reacts to the meetings a person is in
            for a in sorted({m.organizer, *m.invitees}):
                for g, src in cal_of.get(a, [])[:1]:
                    t = m.start - 15.0
                    if start <= t < end:
                        g.tz = g.__dict__.get("tz", tz)
                        topic = (m.topics[0] if m.topics else "meeting").replace("_", " ")
                        g._at(t, [a], start, end, {**src, "topic": topic}, "calendar")
        sim.__dict__["gm_meeting_hook"] = meeting_notices
    return out
