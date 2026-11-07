"""Engine-side scale benchmark for Table 6 (manuscript §5.3/§6.3,
N in {10, 35, 75, 155}).

What this measures: the real DiscreteEventScheduler (SimPy queue,
KnowledgeLedger, live EpistemicValidator gate, SimPerson rule-based
policy) simulating one year per population. Population structure follows
the E8 description in a reduced form: labs of five with mostly
within-lab sharing plus a few cross-lab links; each person makes on average
DISCOVERY_RATE new observations per simulated day, which then propagate
over the share graph with per-agent delays of minutes to hours.

What this does NOT measure: LLM calls, tokens, or GPU cost. The policy here
is rule-based, so calls/day and tokens/day are 0 by construction and are
reported as null rather than as a number. Those columns, and the
dual-validity verdict under an LLM policy, need a served model.

Time unit: minutes (one simulated day = 1440).

Each population size runs in a fresh subprocess so peak RSS is that run's
own (resource.getrusage, Linux KiB).
"""

from __future__ import annotations

import json
import random
import resource
import subprocess
import sys
import time

DAY = 1440.0
DAYS = 365
DISCOVERY_RATE = 0.2  # new observations per person per simulated day
LAB_SIZE = 5


def build(n: int, seed: int):
    from tinytroupe.agent import TinyPerson

    from simulator.agents.sim_person import SimPerson
    from simulator.engine.events import Event
    from simulator.engine.scheduler import DiscreteEventScheduler
    from simulator.engine.world import WorldState
    from simulator.epistemics.knowledge import KnowledgeLedger
    from simulator.epistemics.validator import EpistemicValidator

    rng = random.Random(seed)
    TinyPerson.clear_agents()
    world, ledger = WorldState(), KnowledgeLedger()
    validator = EpistemicValidator(ledger)
    ids = [f"p{i:03d}" for i in range(n)]
    labs = [ids[i:i + LAB_SIZE] for i in range(0, n, LAB_SIZE)]
    agents = {}
    for lab in labs:
        for a in lab:
            mates = [b for b in lab if b != a]
            shares = rng.sample(mates, min(2, len(mates)))
            if rng.random() < 0.15 and n > LAB_SIZE:
                shares.append(rng.choice([b for b in ids if b not in lab]))
            # One delay per agent (SimPerson has a single share_delay).
            agents[a] = SimPerson(a, a, shares_with=shares, share_delay=rng.uniform(5, 240))
            world.register_agent(a)
    sched = DiscreteEventScheduler(world, ledger, validator, agents)
    k = 0
    for a in ids:
        n_obs = sum(1 for _ in range(DAYS) if rng.random() < DISCOVERY_RATE)
        for _ in range(n_obs):
            t = rng.uniform(0, DAYS * DAY)
            cid = f"F{k}"
            k += 1
            world.add_claim(cid, f"observation {cid}", t_from=t)
            sched.seed(Event(f"obs-{cid}", t, "FACT_DISCOVERED", (a,), (a,), (cid,), (a,)))
    return world, ledger, sched


def one_run(n: int, seed: int) -> dict:
    from simulator.evaluation.grounding_checker import check_grounding

    t0 = time.perf_counter()
    world, ledger, sched = build(n, seed)
    t_build = time.perf_counter() - t0
    t1 = time.perf_counter()
    sched.run(until=DAYS * DAY + 1)
    t_run = time.perf_counter() - t1
    events = len(world.event_log)
    sends = sum(1 for e in world.event_log if e.event_type == "EMAIL_SENT")
    g = check_grounding(world, ledger)
    return {
        "n": n,
        "seed": seed,
        "simulated_days": DAYS,
        "claims": len(world.claims),
        "events": events,
        "messages": sends,
        "build_s": t_build,
        "run_s": t_run,
        "events_per_s": events / t_run,
        "sim_days_per_hour": DAYS / (t_run / 3600),
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "uar": g.epistemic_leakage_rate,
        "llm_calls_per_day": None,
        "tokens_per_day": None,
    }


def main(sizes=(10, 35, 75, 155), seeds=(1, 2, 3), out_path: str | None = None) -> list[dict]:
    rows = []
    for n in sizes:
        for s in seeds:
            proc = subprocess.run(
                [sys.executable, "-m", "simulator.evaluation.scale_benchmark", "--one", str(n), str(s)],
                capture_output=True, text=True, check=True,
            )
            rows.append(json.loads(proc.stdout.strip().splitlines()[-1]))
            print(json.dumps(rows[-1]), file=sys.stderr)
    if out_path:
        with open(out_path, "w") as fh:
            json.dump(rows, fh, indent=1)
    return rows


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):
            row = one_run(int(sys.argv[2]), int(sys.argv[3]))
        print(json.dumps(row))
    else:
        main(out_path=sys.argv[1] if len(sys.argv) > 1 else None)
