"""Calibration overlay: apply an empirical profile to a scenario spec.

A profile (calibration/profiles/<name>.json, written by
calibration/fit_structural.py from D_G-train only) replaces the hand-set
behavioral priors of every human agent. Without a `calibration` section a
scenario runs on the hand-set priors (the "uncalibrated" arm).

  calibration:
    profile: enron_v1          # name under calibration/profiles, or a path (no profile: no overlay)
    archetypes: off            # off | sampled | by_role
    moments_suffix: (legacy, optional) select profile["moments<suffix>"]; the default fit is world-invariant
    lofi_profile: enron_v1_lofi  # low-fidelity overlay (default: <profile>_lofi)
    role_map: {trader: enron_high-log_per_window_high-reply_share}   # by_role only
    seed: 0                    # archetype sampling seed (a scenario property)
    org_archetypes: on         # on | off: organizations sample settings from their archetype (org_archetypes.py)
    org_seed: 0                # world seed for those draws (default: generation.seed)

What the overlay sets per human agent:
  weekly_rates      7x24 check-in rates = profile shape (mean 1) x the
                    hand-set baseline's weekly mean (total check-in budget kept)
  (moments: profile["moments"] for the pooled overlay, profile["moments_arch"]
  with archetypes; calibration/fit_moments.py)
  traits.responsiveness   moments-fitted check-in scale x the archetype's
                    relative responsiveness (pooled: 1)
  traits.initiation_rate  rank-preserving quantile map: the agent's rank by
                    its hand-set initiation rate picks the same quantile of
                    the empirical per-actor volume distribution, divided by
                    the pooled median, times the moments-fitted scale
  traits.n_to_dist, cc_rate, n_cc_dist, reply_all
  intent_mix        obligating intents (request, question, chat ping, meeting proposal)
                    rescaled to the empirical question share of new mail
  archetype         behavioral archetype (decision feature ra=<archetype>)
  generation.decision     StatisticalDecision with the profile's es_v1
                    weights (pooled, or the archetype model) plus the
                    moments-fitted intercept shift; gates obligating replies
Explicit per-agent `archetype` wins over sampling. Other traits (channel
preferences, media habit, budgets) and the scenario's schedule modes stay
as authored.
"""

from __future__ import annotations

import copy
import json
import hashlib
import random
from pathlib import Path

import numpy as np

from simulator.agents.profile import DEFAULT_INTENT_MIX, Traits
from simulator.engine.calendar import Schedule, WeeklyBaseline
from simulator.scenario.schema import all_agent_entries

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ROOT / "calibration/profiles"
OBLIGATING_INTENTS = ("routine_request", "question", "chat_ping", "schedule_meeting")


def load_profile(ref: str | Path) -> dict:
    p = Path(ref)
    if not p.suffix:
        p = PROFILES / f"{ref}.json"
    elif not p.is_absolute() and not p.exists():
        p = ROOT / p
    return json.loads(p.read_text())


def load_threads(cal: dict) -> dict:
    """Thread mechanics for the profile: calibration/profiles/<profile>_threads.json (continuation and forward
    rates, calibration/fit_threads.py), then explicit `calibration.threads` values. No file: the legacy
    engine (0, 0)."""
    out = {"continue_p": 0.0, "forward_rate": 0.0, "reply_odds": 1.0, "fatigue": 0.85, "recipient_beta": 2.0,
           "session_alpha": 0.5, "session_beta_min": 45.0, "forward_propensity": 0.3}
    ref = cal.get("profile")
    if isinstance(ref, str) and not Path(ref).suffix and (PROFILES / f"{ref}_threads.json").exists():
        f = json.loads((PROFILES / f"{ref}_threads.json").read_text())
        out.update({k: float(f[k]) for k in out if k in f})
    out.update({k: float(v) for k, v in (cal.get("threads") or {}).items() if k in out and v is not None})
    return out


def handset_weekly_mean() -> float:
    b = WeeklyBaseline.from_schedule(Schedule())
    return float(np.mean(b.rates))


def _rng(key: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha1(key.encode()).hexdigest()[:15], 16))


def sample_activity(pop: dict, shape: np.ndarray, key: str) -> dict:
    """One person's activity, drawn from the population (D_G-train fit):
    their own 7x24 send shape (the archetype shape with Dirichlet noise), a
    personal time shift ~ Normal(0, shift_sd) hours, a day-to-day shift sd
    ~ LogNormal, and a weekend multiplier ~ LogNormal with mean 1. The engine
    (life.py Activity) turns these into a smooth activity level in [0, 1]."""
    r = _rng(key)
    own = jitter_rhythm(shape, float(pop.get("rhythm_kappa") or 0.0), key + ":shape")
    ws = float(pop.get("weekend_sigma", 0.0))
    return {"shape": [round(float(x), 5) for x in own.ravel()],
            "shift_h": round(float(r.normal(0.0, pop.get("shift_sd", 0.0))), 3),
            "day_sd": round(float(r.lognormal(np.log(pop.get("day_sd_median", 1e-9)), pop.get("day_sd_sigma", 0.0))), 3),
            "weekend_mult": round(float(r.lognormal(-ws * ws / 2.0, ws)) if ws > 0 else 1.0, 4),
            "busy_sigma": float(pop.get("busy_sigma", 0.0))}


def jitter_rhythm(rates: np.ndarray, kappa: float, key: str) -> np.ndarray:
    """A person's own 7x24 check-in shape: Dirichlet(kappa * archetype shape),
    rescaled to the archetype's total. kappa <= 0 keeps the archetype shape."""
    if kappa <= 0:
        return rates
    p = rates.ravel() / rates.sum()
    x = _rng(key).dirichlet(np.maximum(kappa * p, 1e-3))
    return (x * rates.sum()).reshape(rates.shape)


def _quantile(sorted_vals: list[float], u: float) -> float:
    return float(np.quantile(np.asarray(sorted_vals), u))


def assign_archetypes(humans: list[dict], profile: dict, mode: str, role_map: dict | None, seed: int) -> dict:
    arch = profile["archetypes"]
    names = sorted(arch)
    shares = [arch[n]["share"] for n in names]
    out = {}
    for a in humans:
        if a.get("archetype"):
            out[a["id"]] = a["archetype"]
            continue
        if mode == "off":
            out[a["id"]] = None
            continue
        if mode == "by_role":
            role = str(a.get("role", "")).lower()
            hit = next((v for k, v in (role_map or {}).items() if k.lower() in role), None)
            if hit is not None:
                out[a["id"]] = hit
                continue
        out[a["id"]] = random.Random(f"{seed}:archetype:{a['id']}").choices(names, shares)[0]
    unknown = {v for v in out.values() if v is not None and v not in arch}
    if unknown:
        raise ValueError(f"unknown archetypes {sorted(unknown)}; profile has {names}")
    return out


LOFI_MAX_PER_MONTH = 60.0  # heavier senders are broadcast identities (lists, automated), not people
LOFI_MAX_TO, LOFI_MAX_CC = 5, 3  # likewise for recipient counts of a low-fidelity person's own mail


def apply_lofi(lofi: list[dict], P: dict, ref: str | None, tracked_ids) -> tuple[dict, str]:
    """Low-fidelity overlay (calibration/fit_lofi.py, D_G-train core): shared
    reply model, read latency, recipient counts and 7x24 shape go into
    calibration.lofi (one copy); each agent's initiation_per_month is the
    rank-preserving quantile map of its authored `activity` (or authored
    rate) onto the non-custodian per-window volume distribution, scaled so
    that all low-fidelity agents together originate the measured ratio of
    non-custodian new mail to custodian-sent mail."""
    name = ref or f"{P.get('name', 'enron_v1')}_lofi"
    L = load_profile(name)
    ib = L["inbound"]
    # A person's own mail: the broadcast tail of the To/Cc counts (Enron's announcements and list traffic)
    # belongs to list and automated identities, so person-to-person counts are truncated and renormalized.
    def trunc(d, k):
        s = sum(d[:k])
        return [round(x / s, 4) for x in d[:k]]
    shared = {"reply": L["reply"], "latency_h_quantiles": L["latency_h_quantiles"],
              "n_to_dist": trunc(ib["n_to_dist"], LOFI_MAX_TO), "cc_share": ib["cc_share"],
              "n_cc_dist": trunc(ib["n_cc_dist"], LOFI_MAX_CC), "weekly_shape": ib["weekly_shape"]}
    if P["pooled"].get("reply_all") is not None:
        shared["reply_all"] = P["pooled"]["reply_all"]
    def act(a):
        r = a.get("reactive") or {}
        return float(r.get("activity", r.get("initiation_per_month", 1.0)))
    order = sorted(lofi, key=lambda a: (act(a), a["id"]))
    u = {a["id"]: (i + 0.5) / len(order) for i, a in enumerate(order)}
    qs = L["inbound"]["volume_per_window_quantiles"]
    levels = L.get("quantile_levels") or list(np.linspace(0, 1, len(qs)))
    raw = {a["id"]: min(float(np.interp(u[a["id"]], levels, qs)), LOFI_MAX_PER_MONTH) for a in lofi}
    vol = P["pooled"]["volume_per_window"]["sorted"]
    # Enron sees non-custodian mail only where it reaches a custodian: aim the visible part at the
    # measured ratio, using the share of each agent's tie weight that points at a tracked agent.
    tracked = set(tracked_ids)
    vis = []
    for a in lofi:
        ties = [(r.get("to"), float(r.get("weight") or 0.4)) for r in a.get("relationships", []) or []]
        tot = sum(w for _, w in ties)
        vis.append(sum(w for x, w in ties if x in tracked) / tot if tot else 0.0)
    f_visible = max(float(np.mean(vis)), 0.05)
    target = ib["new_per_custodian_sent"] * len(tracked) * float(np.mean(vol)) / f_visible
    scale = target / max(sum(raw.values()), 1e-9)
    for a in lofi:
        r = dict(a.get("reactive") or {})
        r["initiation_per_month"] = round(raw[a["id"]] * scale, 4)
        a["reactive"] = r
    shared["_scale"], shared["_f_visible"] = round(scale, 5), round(f_visible, 4)
    return shared, name


def _lofi_full_base(P: dict, pooled: dict, mom: dict, threads: dict, lofi: list[dict], wmean: float):
    """Full-agent traits for a low-fidelity person, from the pooled people-level profile at the person's own
    volume (initiation_per_month over about 190 working hours a month), so that promotion runs the same
    person: the society layer then realizes the same role x style on top (simulator/society/conduct.py)."""
    rates = np.asarray(pooled["weekly_rates"], dtype=float)
    week = [[round(float(x) * wmean, 5) for x in row] for row in rates]
    resp = float(mom.get("responsiveness", 1.0))

    def base(a: dict) -> dict:
        r = a.get("reactive") or {}
        per_month = float(r.get("initiation_per_month") or 1.0)
        t = dict(a.get("traits") or {})
        t.update({"initiation_rate": round(per_month / 190.0, 5), "responsiveness": round(resp, 4),
                  "n_to_dist": pooled.get("n_to_dist"), "n_cc_dist": pooled.get("n_cc_dist"),
                  "cc_rate": pooled.get("cc_rate", 0.25),
                  "reply_all": pooled.get("reply_all") if pooled.get("reply_all") is not None else 0.2,
                  "continue_p": threads["continue_p"], "forward_rate": threads["forward_rate"],
                  "reply_odds": threads["reply_odds"], "fatigue": threads["fatigue"],
                  "recipient_beta": threads["recipient_beta"], "forward_propensity": threads["forward_propensity"]})
        return {"traits": {k: v for k, v in t.items() if v is not None}, "weekly_rates": week}
    return base


def _work_rate(rates: np.ndarray, spop: dict | None, wmean: float) -> float:
    """Check-ins per hour while at work under the profile's check-in rates (weekdays 09-17, after the
    profile's flattening): what the people-level fit says about how often a person looks at mail at work.
    behavior causal_day keeps this rate and lets the person's own day decide when they are at work."""
    lam = float((spop or {}).get("rhythm_flatten") or 0.0)
    r = (1.0 - lam) * rates + lam * rates.mean()
    return round(float(r[:5, 9:17].mean()) * wmean, 5)


def apply_calibration(spec: dict, profile: dict | None = None) -> dict:
    spec = copy.deepcopy(spec)
    cal = dict(spec.get("calibration") or {})
    P = profile or load_profile(cal["profile"])
    mode = cal.get("archetypes", "off")
    seed = int(cal.get("seed", 0))
    defaults = (spec.get("defaults") or {}).get("traits") or {}
    entries = all_agent_entries(spec)
    from simulator.scenario.loader import fidelity_of
    humans = [a for a, g in entries if fidelity_of(a, g) == "high"]
    lofi = [a for a, g in entries if fidelity_of(a, g) == "low"]
    arch_of = assign_archetypes(humans, P, mode, cal.get("role_map"), seed)
    use_arch = mode != "off" or any(a.get("archetype") for a in humans)
    # simulated moments describe people and are shared by every world (fit jointly over scenarios);
    # `moments_suffix` remains only to reproduce legacy runs
    mkey = "moments_arch" if use_arch else "moments"
    mom = P.get(mkey + str(cal.get("moments_suffix", ""))) or P.get(mkey, {})

    hand = {a["id"]: float((a.get("traits") or {}).get("initiation_rate", defaults.get("initiation_rate",
                                                                                    Traits().initiation_rate)))
            for a in humans}
    order = sorted(humans, key=lambda a: (hand[a["id"]], a["id"]))
    u = {a["id"]: (i + 0.5) / len(order) for i, a in enumerate(order)}
    pooled = P["pooled"]
    med = float(np.median(pooled["volume_per_window"]["sorted"]))
    wmean = handset_weekly_mean()
    vscale = float(mom.get("volume_scale", 0.5))
    resp = float(mom.get("responsiveness", 1.0))
    # per-person schedules: scenario override, else the profile's fitted population (None: authored schedules)
    spop = cal.get("schedule_population", P.get("schedule_population"))
    threads = load_threads(cal)
    behavior_set = set((spec.get("generation") or {}).get("behavior") or ())
    causal_day = "causal_day" in behavior_set  # rhythm from sleep, work and habit (society/daylife.py)
    if causal_day:
        from simulator.society import daylife as DL
        from simulator.scenario import org_archetypes as _OA
        year = int(str((spec.get("setting") or {}).get("start", "2001"))[:4])
        _orgs = {o["id"]: o for o in spec.get("organizations", []) or []}

        from simulator.institutions import engine as _PE

        def _position(a):  # the person's position in their organization (institutions/configs), if any
            o = _orgs.get(a.get("org"))
            if not o:
                return None, None
            arch = _OA.archetype_of(o)
            cfg = _PE.load_config(arch) if arch else None
            pos = a.get("position") or (_PE.position_of(a.get("role"), cfg.get("positions") or []) if cfg else None)
            return arch, pos

        def _industry(a):  # the ATUS occupation of the person's position, else their organization's industry
            arch, pos = _position(a)
            occ = DL.occupation_key(arch, pos)
            if occ:
                return occ
            o = _orgs.get(a.get("org"))
            return DL.INDUSTRY_OF.get(_OA.archetype_of(o), "total") if o else "total"
    applied = {}
    for a in humans:
        arch = arch_of[a["id"]]
        b = P["archetypes"][arch] if arch else pooled
        vol = _quantile(b["volume_per_window"]["sorted"], u[a["id"]]) / med
        traits = dict(a.get("traits") or {})
        traits.update({
            "initiation_rate": round(vscale * vol, 4),
            "responsiveness": round(resp * float(b.get("responsiveness_rel", 1.0)), 4),
            "n_to_dist": b["n_to_dist"], "n_cc_dist": b["n_cc_dist"],
            "cc_rate": b["cc_rate"] if b.get("cc_rate") is not None else pooled["cc_rate"],
            "reply_all": pooled.get("reply_all") if pooled.get("reply_all") is not None else Traits().reply_all,
            "continue_p": threads["continue_p"], "forward_rate": threads["forward_rate"],
            "reply_odds": threads["reply_odds"], "fatigue": threads["fatigue"],
            "recipient_beta": threads["recipient_beta"],
            "session_alpha": threads["session_alpha"], "session_beta_min": threads["session_beta_min"],
            "forward_propensity": threads["forward_propensity"],
        })
        a["traits"] = traits
        rates = np.asarray(b["weekly_rates"], dtype=float)
        if causal_day:  # the person's own day; the profile keeps only the weekly check-in total
            a["_day"] = {"key": f"{seed}:day:{a['id']}", "year": year, "work_rate": _work_rate(rates, spop, wmean),
                         "industry": _industry(a), "position": _position(a)[1]}
            DL.realize(a, None)
        elif spop:
            # acting follows the person's sampled activity level (life.py Activity); looking at mail
            # (check-ins) spreads wider than acting, so check-ins use the flattened shape
            # the person's own shape: the deconvolved individual shape when the profile has one
            # (calibration/fit_individual_rhythm.py), else the pooled shape
            ashape = np.asarray(b["activity_shape"], dtype=float) if b.get("activity_shape") else rates
            a["activity"] = sample_activity(spop, ashape, f"{seed}:activity:{a['id']}")
            lam = float(spop.get("rhythm_flatten") or 0.0)
            rates = (1.0 - lam) * rates + lam * rates.mean()
        if not causal_day:
            a["weekly_rates"] = [[round(float(x) * wmean, 5) for x in row] for row in rates]
        q = b.get("question_share_new") or pooled["question_share_new"]
        mix = dict(a.get("intent_mix") or DEFAULT_INTENT_MIX)
        ob = sum(v for k, v in mix.items() if k in OBLIGATING_INTENTS)
        rest = sum(v for k, v in mix.items() if k not in OBLIGATING_INTENTS)
        a["intent_mix"] = {k: round(v * (q / ob if k in OBLIGATING_INTENTS else (1 - q) / rest), 4)
                           for k, v in mix.items()}
        if arch:
            a["archetype"] = arch
        applied[a["id"]] = {"archetype": arch, "initiation_rate": traits["initiation_rate"],
                            "responsiveness": traits["responsiveness"], "volume_quantile": round(u[a["id"]], 3)}
    dec = copy.deepcopy(P["archetype_model"]["decision"] if use_arch else pooled["decision"])
    dec["intercept_shift"] = float(mom.get("intercept_shift", 0.0))
    gen = dict(spec.get("generation") or {})
    gen["decision"] = {"type": "statistical", "weights": dec}
    spec["generation"] = gen
    if lofi and causal_day:
        for a in lofi:
            # checkin_total: the pooled weekly check-in total, used if the person is promoted to a full agent
            a["_day"] = {"key": f"{seed}:day:{a['id']}", "year": year,
                         "work_rate": _work_rate(np.asarray(pooled["weekly_rates"], float), spop, wmean),
                         "industry": _industry(a), "position": _position(a)[1]}
            DL.realize(a, None, lofi=True)
    if lofi:
        cal["lofi"], cal["lofi_profile"] = apply_lofi(lofi, P, cal.get("lofi_profile"),
                                                      [a["id"] for a, _ in entries if a.get("tracked")])
        cal["lofi"].update(continue_p=threads["continue_p"], forward_rate=threads["forward_rate"],
                           reply_odds=threads["reply_odds"], fatigue=threads["fatigue"])
    cal["threads"] = threads
    if cal.get("org_archetypes", "on") != "off":
        # every organization samples its own settings from its archetype, seeded by the world seed
        from simulator.scenario import org_archetypes as OA
        oseed = int(cal.get("org_seed", (spec.get("generation") or {}).get("seed", 0)))
        behavior = (spec.get("generation") or {}).get("behavior") or ()
        if {"society_roles", "society_styles"} & set(behavior):
            # every actor a role x style (simulator/society); both executors realize the same tendencies
            from simulator.society import conduct as SC
            cal["society"] = {"counts": SC.assign(spec, entries, oseed, roles_on="society_roles" in behavior,
                                                  styles_on="society_styles" in behavior,
                                                  override=cal.get("society_override"))}
            base = _lofi_full_base(P, pooled, mom, threads, lofi, wmean)
            cal["society"].update(SC.apply(spec, humans, lofi, oseed,
                                           reshape_activity="activity_reshape" in behavior,
                                           lofi_shared=cal.get("lofi") if "lofi_archetype" in behavior else None,
                                           threads="archetype_threads" in behavior, lofi_traits=base))
        else:
            cal["org_settings"] = OA.apply(spec, humans, lofi, oseed,
                                           reshape_activity="activity_reshape" in behavior,
                                           lofi_shared=cal.get("lofi") if "lofi_archetype" in behavior else None,
                                           threads="archetype_threads" in behavior)
    for a in humans + lofi:  # the day's draw key served the realization; not a scenario field
        a.pop("_day", None)
    cal.update({"applied": applied, "profile_name": P.get("name"), "profile_version": P.get("version"),
                "moments": mom, "archetypes": mode})
    cal.pop("profile_data", None)
    spec["calibration"] = cal
    return spec
