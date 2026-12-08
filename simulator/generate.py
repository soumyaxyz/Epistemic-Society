"""Generate a corpus from a scenario spec.

  python -m simulator.generate scenario.yaml --seed N --out DIR [--days D]
        [--decision rule|statistical] [--decision-weights W.json]
        [--writer template|llm] [--reader identity|noisy|llm] [--p-misread P] [--llm-url URL] [--llm-model NAME]
        [--hawkes] [--include-warmup] [--keep-tags] [--no-index]
        [--calibration PROFILE [--archetypes off|sampled|by_role]]

Rule mode (the default: rule decisions, template writer, identity reader) is
exactly reproducible from spec + seed. LLM writer/reader adapters are opt-in
and need --llm-url (an OpenAI-compatible endpoint); their I/O is logged in
the answer key (llm_calls.jsonl) for replay.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from simulator.runlog import Run
from simulator.scenario.loader import load_spec, build
from simulator.tracking.corpus import write_corpus


def make_slots(a) -> dict:
    kw = {}
    chat = None
    if getattr(a, "llm_cache", None):
        from simulator.slots.llm_cache import CachedChat
        from simulator.evaluation.writer_grid import chat as live_chat
        chat = CachedChat(a.llm_cache, None if a.replay else live_chat, replay_only=a.replay, raise_on_error=True)
    elif a.writer == "llm" or a.reader == "llm":
        from simulator.slots.llm_cache import strict
        from simulator.evaluation.writer_grid import chat as live_chat
        chat = strict(live_chat)
    if a.decision == "statistical":
        kw["decision"] = {"type": "statistical", "weights": a.decision_weights}
    elif a.decision != "rule":
        kw["decision"] = a.decision
    if a.writer == "llm":
        if not a.llm_url:
            raise SystemExit("--writer llm needs --llm-url")
        from simulator.slots.writer import LLMWriter
        kw["writer"] = LLMWriter(a.llm_url, a.llm_model, seed=a.seed, chat=chat, no_think=a.llm_no_think)
    if a.reader == "noisy":
        from simulator.slots.reader import NoisyReader
        kw["reader"] = NoisyReader(p_misread=a.p_misread, seed=a.seed)
    if a.reader == "llm":
        url, model, source = resolve_reader(a)
        if not url:
            raise SystemExit("--reader llm needs --reader-url, --conveyance-url or --llm-url")
        from simulator.slots.reader import LLMReader
        kw["reader"] = LLMReader(url, model, chat=chat, no_think=a.llm_no_think if source == "llm" else True,
                                 seed=a.seed)
        kw["reader"].source = source
    lofi_params = {k: v for k, v in (("reply_rate", getattr(a, "lofi_reply_rate", None)),
                                     ("reply_rate_spread", getattr(a, "lofi_reply_spread", None))) if v is not None}
    if lofi_params:
        kw["lofi_params"] = lofi_params  # the last layer: wins over scenario, agent and calibration values
    if getattr(a, "lofi_writer", "template") == "same" and "writer" in kw:
        kw["lofi_writer"] = kw["writer"]  # low-fidelity agents use the run's writer too (default: template)
    return kw


def resolve_reader(a) -> tuple[str | None, str | None, str]:
    """The LLM reader's endpoint and model (sim-v1.2): the recipients' reader must not read with the
    writer's model or adapter. --reader-url/--reader-model win; else the conveyance reader's (base,
    instruction) model; else the writer's --llm-model, with a warning. Returns (url, model, source)."""
    if getattr(a, "reader_model", None):
        return getattr(a, "reader_url", None) or getattr(a, "conveyance_url", None) or a.llm_url, a.reader_model, "reader"
    if getattr(a, "conveyance_model", None):
        return getattr(a, "reader_url", None) or getattr(a, "conveyance_url", None) or a.llm_url, \
            a.conveyance_model, "conveyance"
    print(f"[reader] warning: no --reader-model or --conveyance-model; the LLM reader uses the writer's model "
          f"{a.llm_model!r}", flush=True)
    return getattr(a, "reader_url", None) or a.llm_url, a.llm_model, "llm"


def _family(model: str | None) -> str:
    import re
    m = re.match(r"[a-z]+", (model or "").lower().split("/")[-1])
    return m.group(0) if m else ""


def make_leak_judge(a, sim):
    """Attach the send-time leak judge to the simulation (before it runs, so evidence is snapshotted
    at each send)."""
    from simulator.slots.leak_judge import LLMLeakJudge, RuleLeakJudge
    if a.audit_url:
        if not a.audit_model:
            raise SystemExit("--audit-url needs --audit-model")
        if a.writer == "llm" and _family(a.audit_model) == _family(a.llm_model):
            print(f"[sendtime-audit] warning: judge {a.audit_model!r} and writer {a.llm_model!r} look like the same "
                  "model family; use an independent judge", flush=True)
        judge = LLMLeakJudge(a.audit_url, a.audit_model, seed=a.seed)
    else:
        judge = RuleLeakJudge()
    sim.leak_judge = judge
    sim.max_regenerations = a.audit_max_regen
    sim.audit_allow_supported = a.audit_allow_supported
    return judge


def make_conveyance_reader(a, sim):
    """D4: attach the render-time conveyance reader (an instruction model that reads each LLM-written
    email and confirms it states every intended claim; the writer rewrites otherwise)."""
    from simulator.slots.reader import LLMReader
    if a.llm_cache:
        from simulator.slots.llm_cache import CachedChat
        from simulator.evaluation.writer_grid import chat as live_chat
        chat = CachedChat(a.llm_cache, None if a.replay else live_chat, replay_only=a.replay, raise_on_error=True)
    else:
        from simulator.slots.llm_cache import strict
        from simulator.evaluation.writer_grid import chat as live_chat
        chat = strict(live_chat)
    sim.conveyance_reader = LLMReader(a.conveyance_url, a.conveyance_model or a.llm_model, chat=chat,
                                      no_think=True, seed=a.seed)
    return sim.conveyance_reader


def parser(prog: str = "python -m simulator.generate", out_required: bool = True) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=prog)
    ap.add_argument("scenario", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=out_required)
    ap.add_argument("--manner-file", type=Path, default=None,
                    help="writer_context: take each person's manner lines from this cached file "
                         "(simulator/slots/manner_cache.py: one fixed model, tagged with model and date) instead of "
                         "asking the writer model; every backend then writes for the same people")
    ap.add_argument("--days", type=float, default=None)
    ap.add_argument("--decision", default="rule", choices=["rule", "statistical", "laya", "llm_in_character"])
    ap.add_argument("--decision-weights", default=None)
    ap.add_argument("--writer", default="template", choices=["template", "llm"])
    ap.add_argument("--reader", default="identity", choices=["identity", "noisy", "llm"])
    ap.add_argument("--p-misread", type=float, default=0.05, help="misreading rate for --reader noisy")
    ap.add_argument("--llm-url", default=None)
    ap.add_argument("--llm-model", default="pkg-sim")
    ap.add_argument("--llm-no-think", action="store_true", help="Qwen3-style models: disable the reasoning trace")
    ap.add_argument("--llm-cache", default=None, help="JSONL cache of LLM outputs keyed by input (replay, counterfactuals)")
    ap.add_argument("--replay", action="store_true", help="serve LLM calls only from --llm-cache")
    ap.add_argument("--defer-render", action="store_true",
                    help="simulate with the template writer, then write the LLM text concurrently "
                         "(simulator/engine/deferred_render.py; identity reader and rule decisions only)")
    ap.add_argument("--llm-concurrency", type=int, default=32, help="parallel LLM calls for --defer-render")
    ap.add_argument("--defer-attempts", type=int, default=6,
                    help="LLM tries per email for --defer-render before the template fallback")
    ap.add_argument("--sendtime-audit", action="store_true",
                    help="check every LLM-written email against its sender's evidence at send time "
                         "(Simulation.closed_world_check); flagged points regenerate, then the certified template")
    ap.add_argument("--audit-url", default=None, help="OpenAI-compatible endpoint of the leak judge "
                                                       "(without it the deterministic rule judge runs)")
    ap.add_argument("--audit-model", default=None, help="leak-judge model; use a different family than the writer's")
    ap.add_argument("--audit-max-regen", type=int, default=2,
                    help="regenerations after a failed gate or send-time check before the template fallback")
    ap.add_argument("--no-wellformed-gate", action="store_true",
                    help="turn off the well-formedness gate on LLM renders (epistemics/wellformed.py); only to "
                         "reproduce runs made before the gate existed")
    ap.add_argument("--audit-allow-supported", action="store_true",
                    help="let a point the sender has evidence for, but the act did not authorize, pass (label iii)")
    ap.add_argument("--conveyance-url", default=None,
                    help="OpenAI-compatible endpoint of the render-time conveyance reader (D4): every LLM-written "
                         "email must state its intended claims or the writer rewrites; without it, unchecked")
    ap.add_argument("--conveyance-model", default=None, help="conveyance-reader model (an instruction model)")
    ap.add_argument("--reader-url", default=None,
                    help="OpenAI-compatible endpoint of the recipients' LLM reader (default: --conveyance-url, "
                         "else --llm-url)")
    ap.add_argument("--reader-model", default=None,
                    help="recipients' LLM reader model, never the writer's adapter (default: --conveyance-model, "
                         "else --llm-model with a warning)")
    ap.add_argument("--hawkes", action="store_true")
    ap.add_argument("--include-warmup", action="store_true")
    ap.add_argument("--keep-tags", action="store_true", help="no effect: email text carries no tags (D1)")
    ap.add_argument("--no-index", action="store_true", help="do not append to results/runs/index.jsonl")
    ap.add_argument("--calibration", default=None,
                    help="calibration profile (name under calibration/profiles or a path) applied as an overlay")
    ap.add_argument("--archetypes", default="off", choices=["off", "sampled", "by_role"])
    ap.add_argument("--org-archetypes", default="on", choices=["on", "off"],
                    help="organizations sample their settings from their archetype (with --calibration)")
    ap.add_argument("--org-seed", type=int, default=None, help="world seed for the organization draws")
    ap.add_argument("--behavior", default="", help="engine behavior switches: 'v5' (all of life.BEHAVIOR_V5), "
                    "a comma list of them, or 'v5,-name' to drop one; empty = sim-v1.2 behavior")
    ap.add_argument("--lofi-reply-rate", type=float, default=None,
                    help="center (median over agents) of the low-fidelity baseline reply rate; default: the fitted rate")
    ap.add_argument("--lofi-reply-spread", type=float, default=None,
                    help="sd of the per-agent logit offset around --lofi-reply-rate (0: one shared rate)")
    ap.add_argument("--lofi-writer", default="template", choices=["template", "same"],
                    help="writer of low-fidelity agents: the cheap template path, or the run's writer")
    ap.add_argument("--threads", default="on", choices=["on", "off"],
                    help="thread mechanics from <profile>_threads.json (off: the legacy engine, no continuation "
                         "or general forwarding)")
    ap.add_argument("--continue-p", type=float, default=None, help="override the profile's thread continuation")
    ap.add_argument("--forward-rate", type=float, default=None, help="override the profile's forward rate")
    ap.add_argument("--reply-odds", type=float, default=None, help="override the profile's reply-odds multiplier")
    ap.add_argument("--fatigue", type=float, default=None, help="override the profile's thread fatigue")
    ap.add_argument("--forward-propensity", type=float, default=None,
                    help="override the profile's forward_propensity (P(forward a severe news item to contacts))")
    ap.add_argument("--busy-sigma", type=float, default=None,
                    help="override the profile's schedule_population busy_sigma (day-to-day busyness, LogNormal sd)")
    ap.add_argument("--session-alpha", type=float, default=None, help="override session_alpha (behavior sessions)")
    ap.add_argument("--session-beta-min", type=float, default=None, help="override session_beta_min (minutes)")
    ap.add_argument("--recipient-beta", type=float, default=None,
                    help="override the profile's recipient_beta (behavior recipient_sampling)")
    ap.add_argument("--society-override", default=None,
                    help="JSON list of {select: {ids | relation | kind: family|org_member | org}, role, style}: "
                         "intervention on roles or styles (simulator/society/conduct.assign)")
    ap.add_argument("--era-offchannel", default=None,
                    help="personal,work: off-channel shift relative to 2001 (default: the world era, conduct.ERA_SHIFT)")
    return ap


def prepare_spec(a) -> dict:
    """The scenario spec with the run's calibration and behavior switches applied (as the run builds it)."""
    spec = load_spec(a.scenario)
    if a.calibration:
        spec["calibration"] = {**(spec.get("calibration") or {}), "profile": a.calibration,
                               "archetypes": a.archetypes}
        spec["calibration"]["org_archetypes"] = a.org_archetypes
        if a.society_override:
            spec["calibration"]["society_override"] = json.loads(a.society_override)
    if a.era_offchannel:
        spec["setting"] = {**(spec.get("setting") or {}),
                           "era_offchannel": [float(x) for x in a.era_offchannel.split(",")]}
        if a.org_seed is not None:
            spec["calibration"]["org_seed"] = a.org_seed
        over = {k: v for k, v in (("continue_p", a.continue_p), ("forward_rate", a.forward_rate),
                                  ("reply_odds", a.reply_odds), ("fatigue", a.fatigue),
                                  ("recipient_beta", a.recipient_beta), ("session_alpha", a.session_alpha),
                                  ("session_beta_min", a.session_beta_min),
                                  ("forward_propensity", a.forward_propensity)) if v is not None}
        if a.threads == "off":
            spec["calibration"]["threads"] = {"continue_p": 0.0, "forward_rate": 0.0}
        elif over:
            spec["calibration"]["threads"] = {**(spec["calibration"].get("threads") or {}), **over}
    if a.busy_sigma is not None and a.calibration and not Path(a.calibration).suffix:
        pf = Path("calibration/profiles") / f"{a.calibration}.json"
        pop = dict(json.loads(pf.read_text()).get("schedule_population") or {})
        pop["busy_sigma"] = a.busy_sigma
        spec["calibration"]["schedule_population"] = pop
    if not a.behavior and a.calibration and not Path(a.calibration).suffix:
        pf = Path("calibration/profiles") / f"{a.calibration}.json"
        if pf.exists():  # the engine behavior the profile was fitted with
            a.behavior = json.loads(pf.read_text()).get("behavior", "")
    if a.behavior:
        from simulator.engine.life import BEHAVIOR_ALL, BEHAVIOR_V5, BEHAVIOR_V6, BEHAVIOR_V7, BEHAVIOR_V8, BEHAVIOR_V9, BEHAVIOR_V10, BEHAVIOR_V11, BEHAVIOR_V12, BEHAVIOR_V13, BEHAVIOR_V14
        want = []
        for tok in [x.strip() for x in a.behavior.split(",") if x.strip()]:
            if tok == "none":
                continue
            if tok == "v5":
                want += list(BEHAVIOR_V5)
            elif tok == "v6":
                want += list(BEHAVIOR_V6)
            elif tok == "v7":
                want += list(BEHAVIOR_V7)
            elif tok == "v8":
                want += list(BEHAVIOR_V8)
            elif tok == "v9":
                want += list(BEHAVIOR_V9)
            elif tok == "v10":
                want += list(BEHAVIOR_V10)
            elif tok == "v11":
                want += list(BEHAVIOR_V11)
            elif tok == "v12":
                want += list(BEHAVIOR_V12)
            elif tok == "v13":
                want += list(BEHAVIOR_V13)
            elif tok == "v14":
                want += list(BEHAVIOR_V14)
            elif tok.startswith("-"):
                want = [w for w in want if w != tok[1:]]
            elif tok in BEHAVIOR_ALL:
                want.append(tok)
            else:
                raise SystemExit(f"unknown behavior switch {tok!r}; known: {BEHAVIOR_ALL}")
        spec["generation"] = {**(spec.get("generation") or {}), "behavior": sorted(set(want))}
        if "vary_people" in want and spec.get("calibration"):
            # the run seed is the world seed: people and organizations are drawn anew for every run
            spec["calibration"].setdefault("seed", a.seed)
            if a.org_seed is None:
                spec["calibration"]["org_seed"] = a.seed
    return spec


def main(argv: list[str] | None = None) -> dict:
    a = parser().parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    inputs = [a.scenario, *([a.manner_file] if a.manner_file else [])]
    with Run("generate", cfg, inputs=inputs, manifest_path=a.out / "manifest.json",
             index=not a.no_index) as run:
        t0 = time.time()
        spec = prepare_spec(a)
        slots = make_slots(a)
        deferred = None
        if a.defer_render:
            if a.writer != "llm" or a.reader != "identity" or a.decision not in ("rule", "statistical"):
                raise SystemExit("--defer-render needs --writer llm, --reader identity and rule or statistical decisions")
            deferred = slots.pop("writer")  # simulate with the template writer; the LLM writes afterwards
            slots.pop("lofi_writer", None)
        res = build(spec, seed=a.seed, days=a.days, hawkes=a.hawkes or None, **slots)
        res.sim.run_seed = a.seed  # keyed draws that never touch the simulation's random streams
        if a.manner_file:
            from simulator.slots import persona as PS
            res.sim.__dict__["manner_file"] = PS.load_manners(a.manner_file)
        res.sim.wellformed_gate = not a.no_wellformed_gate
        judge = make_leak_judge(a, res.sim) if a.sendtime_audit else None
        conveyance = make_conveyance_reader(a, res.sim) if a.conveyance_url else None
        from simulator.agents.profile import AUTHOR_PRIORS
        from simulator.engine.priority import PRIORS
        from simulator.scenario.schema import AUTHOR_PRIORS as SCEN_PRIORS
        run.notes["author_priors"] = {"profile": AUTHOR_PRIORS, "priority": PRIORS, "scenario": SCEN_PRIORS,
                                      "used_by_agent": res.priors_used}
        t_build = time.time() - t0
        res.sim.run(until=res.end, plan_from=0.0)
        rstats = None
        if deferred is not None:
            from simulator.engine.deferred_render import rerender
            sim, same = res.sim, getattr(a, "lofi_writer", "template") == "same"
            # high-fidelity agents write with the LLM (low-fidelity ones too with --lofi-writer same)
            rstats = rerender(sim, deferred, lambda m: same or (m.sender in sim.runtimes and m.sender not in sim.lofi),
                              workers=a.llm_concurrency, attempts=a.defer_attempts)
        t_sim = time.time() - t0 - t_build
        stats = write_corpus(res, a.out, include_warmup=a.include_warmup, strip=not a.keep_tags)
        llm_logs = []
        seen_slots = set()
        for slot in (*res.sim.writers.values(), *res.sim.readers.values(), *([deferred] if deferred else []),
                     *([judge] if judge is not None else []), *([conveyance] if conveyance is not None else [])):
            if id(slot) not in seen_slots:  # one slot instance is shared by every agent
                seen_slots.add(id(slot))
                llm_logs.extend(getattr(slot, "calls", []))
        if llm_logs:
            with (a.out / "answer_key" / "llm_calls.jsonl").open("w", encoding="utf-8") as f:
                for row in llm_logs:
                    f.write(json.dumps(row, default=str) + "\n")
        stats["runtime_s"] = {"build": round(t_build, 2), "simulate": round(t_sim, 2),
                              "total": round(time.time() - t0, 2)}
        if rstats is not None:
            stats["deferred_render"] = rstats
        if getattr(res.sim, "duty_log", None):  # v11: duty-driven availability (simulator/institutions/duties.py)
            dl = res.sim.duty_log
            stats["duties"] = {"n": len(dl), "by_kind": dict(sorted({k: sum(1 for d in dl if d["kind"] == k)
                                                                   for k in {d["kind"] for d in dl}}.items())),
                               "unread_arrived_during": sum(d["unread_arrived_during"] for d in dl),
                               "low_fidelity_deferrals": dict(sorted((res.sim.__dict__.get("duty_deferrals") or {}).items()))}
        if "work_processes" in getattr(res.sim, "behavior", ()):  # v14: queues, observability, displacement
            from simulator.institutions import work as _W
            ws = _W.summary(res.sim)
            stats["work"] = {"queues": ws["queues"], "channels": ws["channels"], "observation": ws["observation"],
                             "assigned_work_hours": ws["assigned_work_hours"],
                             "displaced_exposure_hours": ws["displaced_exposure_hours"]}
            run.notes["observed_channel_share"] = ws["channels"]["observed_share"]
        if getattr(res.sim, "channel_fit_log", None):  # v11: acts whose channel could not carry them
            stats["channel_fit"] = dict(sorted(res.sim.channel_fit_log.items()))
        if a.reader == "llm":
            r = slots["reader"]
            stats["reader_model"] = {"url": r.url, "model": r.model, "source": getattr(r, "source", None)}
            run.notes["reader_model"] = stats["reader_model"]
        (a.out / "stats.json").write_text(json.dumps(stats, indent=1, default=str))
        run.outputs = sorted(p for p in a.out.rglob("*") if p.is_file() and p.name != "manifest.json"
                             and p.parent.name not in ("inbox", "sent"))
        run.metrics = {k: stats[k] for k in ("emails", "acts_all_channels", "reply_rate", "uar", "runtime_s",
                                             "missed_deadlines", "fidelity", "lofi",
                                             "sendtime_audit")}
        run.notes["seed"] = a.seed
        from simulator import SIM_VERSION
        run.notes["sim_version"] = SIM_VERSION
        if res.spec.get("calibration"):
            c = res.spec["calibration"]
            run.notes["calibration"] = {k: c.get(k) for k in ("profile", "profile_name", "profile_version",
                                                              "archetypes", "moments", "applied", "org_settings")}
    print(json.dumps({k: stats[k] for k in ("emails", "acts_all_channels", "reply_rate", "uar", "runtime_s")},
                     default=str))
    return stats


if __name__ == "__main__":
    main()
