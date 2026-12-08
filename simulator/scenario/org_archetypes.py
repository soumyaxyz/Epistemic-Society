"""Organization archetypes: every organization samples its own communication settings.

A world is set with a seed. Every organization in the world draws its settings
from the distribution of its archetype (energy trading, bank, law firm, ...),
its departments vary around the organization, and its people vary around their
department. Worlds therefore differ by sampling, with no per-world tuning.

The archetype distributions are built in from general descriptions of how each
kind of organization communicates; no archetype is fitted to a corpus. Each
setting is a multiplier on the people-level calibration profile (fitted on
D_G-train), drawn on the log scale, or a shift in hours:

  volume          initiation rate (messages started)
  responsiveness  check-in rate (how fast mail is seen)
  external        weight of ties to people in other organizations
  cc              P(Cc on a new email)
  recipients      tilt of the To and Cc count distributions (+: more recipients)
  start_h         shift of the working day (hours; + later)
  offhours        check-in rate outside 08:00-18:00 on weekdays
  weekend         check-in rate on Saturday and Sunday
  reply_all       P(reply-all)
  continuation    P(a closing reply draws a follow-up question): how long conversations run
  forward         P(passing facts on to contacts who lack them)
  reply           odds of answering mail at all
  latency         read and reply delay of low-fidelity people (full agents: through responsiveness)

`draw(archetype, key)` gives one organization's settings (mean + sd * z with
z ~ N(0, 1) seeded by the key); departments and people add their own draws
with smaller spreads (DEPT_SCALE, PERSON_SCALE of the archetype's spread). Timing settings (TIMING) take the
archetype's centre without a spread.
"""

from __future__ import annotations

import hashlib
import math
import re

import numpy as np

SETTINGS = ("volume", "responsiveness", "external", "cc", "recipients", "start_h", "offhours", "weekend", "reply_all",
            "continuation", "forward", "reply", "latency")
LOG_SETTINGS = {"volume", "responsiveness", "external", "cc", "offhours", "weekend", "reply_all", "continuation",
                "forward", "reply", "latency"}
DEPT_SCALE = 0.4
# Timing settings move the centre only: the calibrated per-person rhythm (calibration.py: shift_sd, rhythm_kappa,
# weekend_sigma) already carries how people differ in when they work, so organization, department and person
# draws of start_h, offhours and weekend would spread the same variation twice (engine v1.0).
TIMING = ("start_h", "offhours", "weekend")
PERSON_SCALE = 0.6
WORK_HOURS = (8, 18)


def _m(volume=1.0, responsiveness=1.0, external=1.0, cc=1.0, recipients=0.0, start_h=0.0, offhours=1.0,
       weekend=1.0, reply_all=1.0, continuation=1.0, forward=1.0, reply=1.0, latency=1.0, sd=0.25, sd_h=0.5,
       why=""):
    """Archetype: centre per setting (multipliers; recipients a tilt; start_h hours) and spreads."""
    centre = dict(volume=volume, responsiveness=responsiveness, external=external, cc=cc, recipients=recipients,
                  start_h=start_h, offhours=offhours, weekend=weekend, reply_all=reply_all,
                  continuation=continuation, forward=forward, reply=reply, latency=latency)
    spread = {s: (sd_h if s == "start_h" else 0.15 if s == "recipients" else sd) for s in SETTINGS}
    return {"centre": centre, "spread": spread, "why": why}


# Centres are relative to the people-level profile, whose anchor is an energy-trading firm (D_G-train).
ARCHETYPES: dict[str, dict] = {
    "energy_trading": _m(why="the profile's own anchor: deal-driven desks, dense internal mail, early starts"),
    "refining_marketing": _m(volume=0.9, external=1.1, offhours=1.3, weekend=1.4, start_h=-0.5,
                             why="continuous plant operations and shift work add evening and weekend mail"),
    "tech_software": _m(volume=0.6, responsiveness=0.8, external=1.4, cc=0.75, recipients=-0.1, start_h=1.0,
                        offhours=1.5, weekend=1.3, reply_all=0.8, continuation=0.6, forward=0.8, sd=0.3,
                        why="chat carries routine internal traffic, so email is sparser and leans external; "
                            "back-and-forth moves to chat, so email threads stay short; "
                            "flexible, later and distributed hours"),
    "bank": _m(volume=1.0, external=1.2, cc=1.3, recipients=0.1, start_h=-0.5, offhours=0.8, weekend=0.6,
               forward=1.3, why="compliance copies and approval chains (mail is passed up for sign-off); market "
                                "hours; little weekend mail"),
    "investment_capital": _m(volume=1.1, responsiveness=1.2, external=1.5, offhours=1.3, weekend=1.0,
                             why="deal teams and clients outside the firm; long days"),
    "consultancy": _m(volume=1.1, responsiveness=1.1, external=1.8, cc=1.3, offhours=1.4, weekend=1.2, reply=1.2,
                      latency=0.7, why="client-facing work: most mail crosses the firm boundary and clients get "
                                       "fast answers; travel and late hours"),
    "law_firm": _m(volume=1.0, external=1.6, cc=1.4, recipients=0.1, offhours=1.4, weekend=1.3, continuation=1.3,
                   latency=0.8, why="matters run with clients and opposing counsel (negotiation runs long "
                                    "threads); partners copied; billable late hours"),
    "utility": _m(volume=0.8, responsiveness=0.8, external=0.8, start_h=-1.0, offhours=0.9, weekend=0.8,
                  why="regulated, procedure-bound, early-shift office work"),
    "midstream": _m(volume=0.85, external=1.0, start_h=-0.5, offhours=1.1, weekend=1.2,
                    why="pipeline scheduling runs every day; nominations by deadline"),
    "government": _m(volume=0.7, responsiveness=0.6, external=0.9, cc=1.3, recipients=0.15, start_h=-0.5,
                     offhours=0.5, weekend=0.4, continuation=0.8, forward=1.4, reply=0.8, latency=1.8,
                     why="formal chains of review: mail is routed onward, answered slowly and formally; fixed "
                         "office hours"),
    "vendor_services": _m(volume=0.9, external=1.5, offhours=0.9, weekend=0.7, reply=1.2, latency=0.8,
                          why="account and support staff whose mail goes to customers and who answer it"),
    "university": _m(volume=1.0, responsiveness=0.7, external=1.2, cc=0.8, start_h=0.5, offhours=1.5,
                     weekend=1.6, forward=2.0, reply=0.7, latency=2.0, sd=0.3,
                     why="self-scheduled academic work; evenings and weekends; next-business-day reply norms "
                         "(24-48 h windows: UMass Amherst email protocols, Lindenwood and Guelph policies); "
                         "under load a smaller share of mail is answered (Kooti et al. 2015); calls for papers, "
                         "seminar notices and grant announcements are routinely forwarded"),
    "hospital": _m(volume=0.7, responsiveness=0.7, external=0.8, start_h=-1.0, offhours=1.6, weekend=1.8,
                   reply=0.9, latency=1.4,
                   why="clinical messaging runs through the EHR in-basket, so email carries committees, scheduling, "
                       "education and administration (lower volume); physicians read email between clinical duties "
                       "and after hours: 5.9 of an 11.4-hour workday in the EHR, 1.4 h after clinic hours (Arndt et "
                       "al. 2017, Ann Fam Med 15:419), about 1.5 h/day of EHR work outside office hours (Tai-Seale "
                       "et al. 2017, Health Aff 36:655); round-the-clock shifts and call put mail on evenings and "
                       "weekends; day shifts and rounds start about 07:00"),
    "default": _m(sd=0.2, why="an organization of unknown kind"),
    # ---- contexts of people outside a modeled organization (simulator/society/roles.py). Settings describe
    # when and how much such a person writes to their contacts, relative to the same anchor. Timing follows the
    # American Time Use Survey (BLS ATUS 2023: hours by employment status, day of week); magnitudes E3.
    "school": _m(volume=0.6, start_h=-1.5, offhours=0.8, weekend=0.5,
                 why="the school day runs about 07:30-15:30 on weekdays (ATUS: teachers); grading in evenings"),
    "service_shift": _m(volume=0.3, start_h=2.0, offhours=1.8, weekend=2.0, latency=1.5,
                        why="retail and food service: evening and weekend shifts, little email at work (ATUS: "
                            "service occupations work weekends more often)"),
    "field_shift": _m(volume=0.3, start_h=-2.0, offhours=1.4, weekend=1.3, latency=1.5,
                      why="construction, plant and transport work: early shifts away from a desk"),
    "household": _m(volume=0.5, start_h=0.5, offhours=1.5, weekend=1.2,
                    why="home and care work fills the day; personal mail in daytime gaps and evenings (ATUS: "
                        "household activities and caring by people not employed)"),
    "retired": _m(volume=0.5, start_h=1.0, offhours=1.2, weekend=1.5, latency=1.5,
                  why="no work week: weekday and weekend mail alike, later mornings (ATUS: age 65+)"),
    "college": _m(volume=0.4, start_h=3.0, offhours=2.2, weekend=1.8, latency=1.8,
                  why="classes and study through the day, communication late in the evening and on weekends"),
    "school_student": _m(volume=0.1, start_h=7.0, offhours=2.0, weekend=2.0, latency=2.0,
                         why="teenagers write after school and on weekends; email is their least-used channel "
                             "(Pew Research Center, Teens and Technology)"),
    "job_seeking": _m(volume=0.6, start_h=1.0, weekend=1.0, why="no fixed work week; applications in daytime"),
    "self_employed": _m(volume=0.8, offhours=1.5, weekend=1.4,
                        why="own hours: more evening and weekend work (ATUS: self-employed)"),
}

# outside-organization kinds in the scenario briefs -> archetype
KIND_ARCHETYPE = {"counterparty": "energy_trading", "shipping": "vendor_services", "bank": "bank",
                  "law_firm": "law_firm", "regulator": "government", "vendor": "vendor_services",
                  "consultant": "consultancy"}
# fallback for organizations without an archetype: words in the name
NAME_RULES = [(r"\b(hospital|medical center|health system|clinic)\b", "hospital"), (r"\bbank\b", "bank"), (r"\bcapital\b", "investment_capital"), (r"\b(llp|law)\b", "law_firm"),
              (r"\b(consulting|advisors|partners)\b", "consultancy"), (r"\butilit", "utility"),
              (r"\bpipeline\b", "midstream"), (r"\b(commission|board|authority|office|inspectorate|department)\b",
                                                "government"),
              (r"\b(university|college|institute)\b", "university"),
              (r"\b(energy|gas|power|resources|petroleum|marketing|trading)\b", "energy_trading")]


# Network structure each archetype implies, used by the scenario builder when it drafts an organization (the
# behaviour settings above act later, at generation). Per tracked person: close colleagues, staff dealt with
# occasionally, outside contacts (split over the organization's outside kinds), family and friends; per
# department: untracked staff (dept_size); insularity: own-department share of internal ties and the within /
# between department tie probabilities. "default" is the template the builder used before archetypes reached
# it, so an organization of unknown kind builds as before. Author priors from how each kind of organization
# works (evidence E3 unless a source is named); the interview's low / medium / high shift around them.
STRUCTURE: dict[str, dict] = {
    "default": dict(colleagues=2, occasional=6, outside=10.0, family=3, dept_size=20,
                    own_dept_share=0.7, p_in=0.25, p_out=0.05,
                    why="the scenario builder's original template"),
    "hospital": dict(colleagues=3, occasional=8, outside=4.0, dept_size=40, own_dept_share=0.85, p_in=0.35, p_out=0.02,
                     why="care teams and departments are large and run on shifts, so each physician works with many "
                         "colleagues inside the unit; clinical work stays in the hospital, so outside contacts are few "
                         "(referrals, transfers, public health)"),
    "university": dict(colleagues=2, occasional=4, outside=14.0, dept_size=15, own_dept_share=0.5, p_in=0.15,
                       p_out=0.08,
                       why="small research groups in loosely coupled departments; collaborators, students and "
                           "funders sit in other institutions, so outside contacts are many"),
    "government": dict(colleagues=2, occasional=6, outside=6.0, dept_size=30, own_dept_share=0.85, p_in=0.3, p_out=0.02,
                       why="units in a chain of command; mail goes up and down the unit more than across it"),
    "energy_trading": dict(outside=12.0, why="desks deal with many counterparties, brokers and schedulers"),
    "refining_marketing": dict(outside=10.0, dept_size=30, own_dept_share=0.8,
                               why="plant departments are large and shift-based; trading desks face counterparties"),
    "bank": dict(outside=10.0, own_dept_share=0.8, why="clients outside, compliance and approval chains inside"),
    "investment_capital": dict(outside=14.0, dept_size=12, why="small deal teams, clients and counterparties outside"),
    "consultancy": dict(outside=16.0, dept_size=15, own_dept_share=0.6, why="client-facing project teams"),
    "law_firm": dict(outside=14.0, dept_size=15, why="matters run with clients and opposing counsel"),
    "utility": dict(outside=6.0, dept_size=30, own_dept_share=0.8, why="regulated, procedure-bound units"),
    "midstream": dict(outside=10.0, dept_size=25, why="shippers and schedulers outside, operations inside"),
    "tech_software": dict(outside=10.0, dept_size=15, own_dept_share=0.6, why="product teams, customers and vendors"),
    "vendor_services": dict(outside=14.0, dept_size=15, why="account and support staff whose contacts are customers"),
}


def structure_of(arch: str) -> dict:
    """The archetype's network structure, missing entries from the builder's default template."""
    s = {**STRUCTURE["default"], **STRUCTURE.get(arch, {})}
    s.pop("why", None)
    return s


# words in a builder-drafted organization's name or outside-contact kind -> archetype (the builder's kinds are
# free text such as "army reserve units" or "health insurers"; NAME_RULES cover the remaining words)
TEXT_RULES = [(r"\b(army|reserve|military|national guard|guard unit|navy|air force|veteran)", "government"),
              (r"\b(universit|college|academic|school of|research (center|institute|group))", "university"),
              (r"\b(hospital|medical|clinic|physician|health system|nurs)", "hospital"),
              (r"\b(journal|conference|publisher|venue)", "vendor_services"),
              (r"\b(county|city of|state|federal|department of|agency|ministry|public health|health department|"
               r"regulator|commission|embassy|consulate)", "government"),
              (r"\b(insur|payer|health plan)", "vendor_services"),
              (r"\b(refiner|refinery)", "refining_marketing"),
              (r"\b(oil|gas|energy|petroleum|crude)\b", "energy_trading"),
              (r"\b(vendor|supplier|staffing|agency nurse|contractor)", "vendor_services"),
              (r"\b(bank|lender)", "bank"), (r"\b(law|counsel|attorney)", "law_firm"),
              (r"\b(consult|advis)", "consultancy"), (r"\b(software|tech)", "tech_software")]


def archetype_for_text(text: str) -> str | None:
    t = (text or "").lower()
    for pat, arch in TEXT_RULES:
        if re.search(pat, t):
            return arch
    return None


def archetype_of(org: dict) -> str:
    if org.get("archetype"):
        if org["archetype"] not in ARCHETYPES:
            raise ValueError(f"organization {org.get('id')}: unknown archetype {org['archetype']!r}")
        return org["archetype"]
    if org.get("kind") in KIND_ARCHETYPE:
        return KIND_ARCHETYPE[org["kind"]]
    name = (org.get("name") or "").lower()
    for pat, arch in NAME_RULES:
        if re.search(pat, name):
            return arch
    return "default"


def _z(key: str) -> float:
    h = hashlib.sha256(key.encode()).digest()
    return float(np.random.default_rng(int.from_bytes(h[:8], "little")).standard_normal())


def draw(arch: str, key: str, scale: float = 1.0, centre: dict | None = None) -> dict:
    """One draw of every setting around `centre` (default: the archetype's centre), on the log scale for
    multipliers; `scale` shrinks the archetype's spread (departments, people)."""
    A = ARCHETYPES[arch]
    c = centre or A["centre"]
    out = {}
    for s in SETTINGS:
        z = _z(f"{key}:{s}")
        sd = 0.0 if s in TIMING else A["spread"][s] * scale
        out[s] = (c[s] * math.exp(sd * z - 0.5 * sd * sd)) if s in LOG_SETTINGS else (c[s] + sd * z)
    return out


def tilt(dist: list[float] | None, theta: float) -> list[float] | None:
    if not dist:
        return dist
    p = np.asarray(dist, float) * np.exp(theta * np.arange(len(dist)))
    return [round(float(x), 6) for x in p / p.sum()]


def reshape_week(rates: np.ndarray, s: dict) -> np.ndarray:
    """Shift the working day by start_h, scale weekday off-hours and weekend rates; keep the weekly total."""
    r = np.asarray(rates, float).copy()
    total = r.sum()
    sh = float(s["start_h"])
    if abs(sh) > 1e-9:  # fractional circular shift of each day's 24 hours
        lo = math.floor(sh)
        fr = sh - lo
        r = (1 - fr) * np.roll(r, lo, axis=1) + fr * np.roll(r, lo + 1, axis=1)
    off = np.ones(24)
    off[:WORK_HOURS[0]] = off[WORK_HOURS[1]:] = s["offhours"]
    r[:5] *= off
    r[5:] *= s["weekend"]
    return r * (total / max(r.sum(), 1e-12))


def longer_chains(fatigue: float, c: float) -> float:
    """Fatigue under continuation multiplier c: the per-message drop (1 - fatigue) divides by c."""
    return round(min(max(1.0 - (1.0 - fatigue) / max(c, 1e-6), 0.05), 0.99), 5)


def thread_knobs(t: dict, s: dict) -> None:
    """Behavior archetype_threads on one full agent's traits (in place)."""
    if "forward_propensity" in t:
        t["forward_propensity"] = round(min(float(t["forward_propensity"]) * s["forward"], 0.95), 5)
    if "fatigue" in t:
        t["fatigue"] = longer_chains(float(t["fatigue"]), s["continuation"])
    if "recipient_beta" in t:
        t["recipient_beta"] = round(float(t["recipient_beta"]) * math.exp(-2.0 * s["recipients"]), 5)


def realize_full(a: dict, s: dict, *, reshape_activity: bool = False, threads: bool = False) -> None:
    """One person's settings `s` through the full-agent executor: traits, check-in rates, activity shape."""
    t = a.setdefault("traits", {})
    for k, key in (("initiation_rate", "volume"), ("responsiveness", "responsiveness")):
        if k in t:
            t[k] = round(float(t[k]) * s[key], 5)
    if "cc_rate" in t:
        t["cc_rate"] = round(min(float(t["cc_rate"]) * s["cc"], 0.9), 5)
    if "reply_all" in t:
        t["reply_all"] = round(min(float(t["reply_all"]) * s["reply_all"], 0.95), 5)
    if "continue_p" in t:
        t["continue_p"] = round(min(float(t["continue_p"]) * s["continuation"], 0.95), 5)
    if "forward_rate" in t:
        t["forward_rate"] = round(min(float(t["forward_rate"]) * s["forward"], 0.95), 5)
    t["reply_mult"] = round(s["reply"], 5)
    if threads:
        thread_knobs(t, s)
    if "responsiveness" in t:  # a full agent's delay is its check-in rate
        t["responsiveness"] = round(float(t["responsiveness"]) / s["latency"], 5)
    t["n_to_dist"] = tilt(t.get("n_to_dist"), s["recipients"])
    t["n_cc_dist"] = tilt(t.get("n_cc_dist"), s["recipients"])
    if a.get("_day"):  # behavior causal_day: the organization's settings enter the person's day itself
        from simulator.society import daylife as DL
        DL.realize(a, s)
        return
    if a.get("weekly_rates") is not None:
        a["weekly_rates"] = [[round(float(x), 5) for x in row]
                             for row in reshape_week(np.asarray(a["weekly_rates"]), s)]
    act = a.get("activity")
    if reshape_activity and act and act.get("shape") and len(act["shape"]) == 168:
        # the shape that decides acting (life.Activity) follows the organization's rhythm too
        act["shape"] = [round(float(x), 6) for x in
                        reshape_week(np.asarray(act["shape"], float).reshape(7, 24), s).ravel()]


def realize_lofi(a: dict, s: dict, *, lofi_shared: dict | None = None, threads: bool = False) -> None:
    """The same settings through the low-fidelity executor: reactive parameters around the shared profile."""
    r = a.setdefault("reactive", {})
    if "initiation_per_month" in r:
        r["initiation_per_month"] = round(float(r["initiation_per_month"]) * s["volume"], 4)
    r["continue_mult"] = round(s["continuation"], 5)
    r["forward_mult"] = round(s["forward"], 5)
    r["reply_mult"] = round(s["reply"], 5)
    r["latency_mult"] = round(s["latency"] / s["responsiveness"], 5)
    if threads and lofi_shared and lofi_shared.get("fatigue") is not None:
        r["fatigue"] = longer_chains(float(lofi_shared["fatigue"]), s["continuation"])
    if a.get("_day"):  # behavior causal_day
        from simulator.society import daylife as DL
        DL.realize(a, s, lofi=True)
    if lofi_shared:
        ws = None if a.get("_day") else lofi_shared.get("weekly_shape")
        if ws is not None and np.asarray(ws).shape == (7, 24):
            r["weekly_shape"] = [[round(float(x), 5) for x in row]
                                 for row in reshape_week(np.asarray(ws, float), s)]
        if lofi_shared.get("cc_share") is not None:
            r["cc_share"] = round(min(float(lofi_shared["cc_share"]) * s["cc"], 0.9), 5)
        for k in ("n_to_dist", "n_cc_dist"):
            if lofi_shared.get(k):
                r[k] = tilt(lofi_shared[k], s["recipients"])


def apply(spec: dict, humans: list[dict], lofi: list[dict], seed: int, reshape_activity: bool = False,
          lofi_shared: dict | None = None, threads: bool = False) -> dict:
    """Draw every organization's settings and apply them to its people (in place). Returns the record.
    lofi_shared (behavior lofi_archetype): the shared low-fidelity profile (calibration.lofi); each low-fidelity
    person then gets its own weekly shape, Cc share and To/Cc counts from it under the person's settings.
    threads (behavior archetype_threads): the settings also reach the thread knobs they describe: forward scales
    forward_propensity (passing news on), continuation moves fatigue toward 1 (longer chains), recipients lowers
    recipient_beta (mail spread over more ties)."""
    orgs = {o["id"]: o for o in spec.get("organizations", []) or []}
    org_draw, dept_draw, arch = {}, {}, {}
    for oid, o in orgs.items():
        arch[oid] = archetype_of(o)
        org_draw[oid] = draw(arch[oid], f"{seed}:org:{oid}")
    org_of = {a["id"]: a.get("org") for a in humans + lofi}

    def settings_for(a: dict) -> dict | None:
        oid = a.get("org")
        if oid not in orgs:
            return None
        base = org_draw[oid]
        d = a.get("department")
        if d:
            k = (oid, d)
            if k not in dept_draw:
                dept_draw[k] = draw(arch[oid], f"{seed}:dept:{oid}:{d}", DEPT_SCALE, base)
            base = dept_draw[k]
        return draw(arch[oid], f"{seed}:person:{a['id']}", PERSON_SCALE, base)

    def scale_external(a: dict, f: float) -> None:
        own = a.get("org")
        for r in a.get("relationships", []) or []:
            other = org_of.get(r.get("to"))
            if other and own and other != own and r.get("type") not in ("family", "friend"):
                r["weight"] = round(min(float(r.get("weight") or 0.4) * f, 1.0), 4)

    for a in humans:
        s = settings_for(a)
        if s is None:
            continue
        realize_full(a, s, reshape_activity=reshape_activity, threads=threads)
        scale_external(a, s["external"])
    for a in lofi:
        s = settings_for(a)
        if s is None:
            continue
        realize_lofi(a, s, lofi_shared=lofi_shared, threads=threads)
        scale_external(a, s["external"])
    return {"seed": seed, "organizations": {oid: {"archetype": arch[oid],
                                                  **{k: round(v, 4) for k, v in org_draw[oid].items()}}
                                            for oid in orgs}}
