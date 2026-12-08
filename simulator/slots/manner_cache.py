"""Manner file: each person's manner lines written ONCE by one fixed model, stored with that model and the date.

Interim rule for backend comparisons (Phase 1.b): every writer backend reads the same file (generate --manner-file),
so all backends write for the same people. The person's personal style is a per-seed draw (vary_people), so the
file holds manners[seed][agent] = {prompt, text}; a person whose prompt is the same in several seeds gets one call.
The prompt is persona.manner_prompt over persona.sender_fields (occupation, organization, seniority, style): no
events, no names of others. Evidence level E3. Scenario-builder integration comes later (DECISIONS 2026-12-07).

The file belongs to the scenario: it is stored next to it, in simulator/scenario/manners/<scenario id>.json, and
every run of every backend passes it with --manner-file.

  python -m simulator.slots.manner_cache SCENARIO --seeds 1000 1001 1002 --llm-url URL --llm-model pkg-sim \
      --model-tag Qwen/Qwen3-32B [--llm-no-think] [--out simulator/scenario/manners/<scenario id>.json]
      [--calibration enron_v10 --archetypes off --behavior v14]   (the run settings: they decide the people)
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

from simulator.slots import persona as PS


def writers(sim) -> list[str]:
    """The people whose email the run's writer renders with writer context: high-fidelity humans."""
    return sorted(a for a in sim.profiles if a in sim.runtimes and a not in sim.lofi
                  and sim.actor_types.get(a, "human") == "human")


ROOT = Path(__file__).resolve().parents[2]
MANNERS = ROOT / "simulator/scenario/manners"


def _rel(p: Path) -> str:
    """The scenario path relative to the repository (no machine paths in a committed file)."""
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name


def default_out(scenario: Path) -> Path:
    from simulator.scenario.loader import load_spec
    return MANNERS / f"{load_spec(scenario)['scenario']['id']}.json"


def fields_for(scenario: Path, seed: int, calibration: str = "enron_v10", archetypes: str = "off",
               behavior: str = "v14") -> dict[str, dict]:
    """persona.sender_fields of every writer of the run with these settings (the run builds the same people)."""
    from simulator import generate as G
    from simulator.scenario.loader import build
    a = G.parser(out_required=False).parse_args([str(scenario), "--seed", str(seed), "--calibration", calibration,
                                                 "--archetypes", archetypes, "--behavior", behavior])
    res = build(G.prepare_spec(a), seed=seed, days=a.days)
    return {p: PS.sender_fields(res.sim, p) for p in writers(res.sim)}


def prompts_for(scenario: Path, seed: int, calibration: str, archetypes: str, behavior: str) -> dict[str, str]:
    return {p: PS.manner_prompt(f) for p, f in fields_for(scenario, seed, calibration, archetypes, behavior).items()}


def make(scenario: Path, seeds: list[int], chat, url: str, model: str, model_tag: str, date: str | None = None,
         calibration: str = "enron_v10", archetypes: str = "off", behavior: str = "v14", no_think: bool = False,
         gen_seed: int = 0) -> dict:
    done: dict[tuple[str, str], str | None] = {}
    out: dict[str, dict] = {}
    for s in seeds:
        rows = {}
        for agent, prompt in prompts_for(scenario, s, calibration, archetypes, behavior).items():
            if (agent, prompt) not in done:
                res = chat(url, model, prompt, 120, gen_seed, no_think=no_think)
                done[agent, prompt] = " ".join((res.get("text") or "").split())[:400] or None
            rows[agent] = {"prompt": prompt, "text": done[agent, prompt]}
        out[str(s)] = rows
    return {"model": model_tag, "served_as": model, "date": date or dt.date.today().isoformat(),
            "scenario": _rel(scenario), "scenario_sha256": hashlib.sha256(Path(scenario).read_bytes()).hexdigest(),
            "seeds": list(seeds), "settings": {"calibration": calibration, "archetypes": archetypes,
                                               "behavior": behavior, "no_think": no_think, "gen_seed": gen_seed,
                                               "max_tokens": 120},
            "level": "E3", "source": "fixed-model fallback (persona.manner_prompt); one file for every backend",
            "calls": len(done), "manners": out}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.slots.manner_cache")
    ap.add_argument("scenario", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--llm-url", required=True)
    ap.add_argument("--llm-model", default="pkg-sim", help="served model name")
    ap.add_argument("--model-tag", required=True, help="the model's real identity (HF id), stored in the file")
    ap.add_argument("--llm-no-think", action="store_true")
    ap.add_argument("--calibration", default="enron_v10")
    ap.add_argument("--archetypes", default="off")
    ap.add_argument("--behavior", default="v14")
    ap.add_argument("--date", default=None)
    ap.add_argument("--out", type=Path, default=None, help="default: simulator/scenario/manners/<scenario id>.json")
    a = ap.parse_args(argv)
    from simulator.evaluation.writer_grid import chat
    d = make(a.scenario, a.seeds, chat, a.llm_url, a.llm_model, a.model_tag, a.date, a.calibration, a.archetypes,
             a.behavior, a.llm_no_think)
    a.out = a.out or default_out(a.scenario)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    n = sum(len(v) for v in d["manners"].values())
    print(json.dumps({"out": str(a.out), "people_x_seeds": n, "calls": d["calls"],
                      "empty": sum(1 for v in d["manners"].values() for r in v.values() if not r["text"])}))


if __name__ == "__main__":
    main()
