"""Calibration overlay: apply an empirical profile to a scenario spec.

A profile (calibration/profiles/<name>.json, written by
calibration/fit_structural.py from D_G-train only) replaces the hand-set
behavioral priors of every human agent. Without a `calibration` section a
scenario runs on the hand-set priors (the "uncalibrated" arm).

  calibration:
    profile: enron_v1          # name under calibration/profiles, or a path
    archetypes: off            # off | sampled | by_role
    role_map: {trader: enron_high-log_per_window_high-reply_share}   # by_role only
    seed: 0                    # archetype sampling seed (a scenario property)

What the overlay sets per human agent (docs/calibration.md lists the corpus
statistic behind each):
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


def handset_weekly_mean() -> float:
    b = WeeklyBaseline.from_schedule(Schedule())
    return float(np.mean(b.rates))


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


def apply_calibration(spec: dict, profile: dict | None = None) -> dict:
    spec = copy.deepcopy(spec)
    cal = dict(spec.get("calibration") or {})
    P = profile or load_profile(cal["profile"])
    mode = cal.get("archetypes", "off")
    seed = int(cal.get("seed", 0))
    defaults = (spec.get("defaults") or {}).get("traits") or {}
    entries = all_agent_entries(spec)
    humans = [a for a, g in entries if (g or {}).get("kind") != "automated" and a.get("kind") != "automated"]
    arch_of = assign_archetypes(humans, P, mode, cal.get("role_map"), seed)
    use_arch = mode != "off" or any(a.get("archetype") for a in humans)
    mom = P.get("moments_arch" if use_arch else "moments", {})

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
        })
        a["traits"] = traits
        a["weekly_rates"] = [[round(x * wmean, 5) for x in row] for row in b["weekly_rates"]]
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
    cal.update({"applied": applied, "profile_name": P.get("name"), "profile_version": P.get("version"),
                "moments": mom, "archetypes": mode})
    cal.pop("profile_data", None)
    spec["calibration"] = cal
    return spec
