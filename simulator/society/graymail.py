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

Nobody answers an automated sender (behavior graymail): people read, ignore or forward it. It costs attention:
it fills a full agent's inbox like any mail, so a crowded inbox delays the human mail behind it.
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

        def go():
            cid = sim.originate(self.id, f"{src['name']}: notice {self.sent + 1}", kind="notice", topics=(),
                                category="routine")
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
    for sid, src in sorted(sources.items()):
        g = GraymailSource(sim, sid, src["name"], domain=domain_of(src))
        g.start(src, start, end, tz)
        out[sid] = len(src["subscribers"])
    return out
