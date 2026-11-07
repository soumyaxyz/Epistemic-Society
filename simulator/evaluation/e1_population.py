"""E1 population benchmark: Table 3 over many randomized worlds, with
uncertainty, instead of one hand-built 10-probe world (baselines.py).

Why this exists. baselines.py scores each authorization mechanism against a
fixed probe suite from ONE world. That gives Table 3's UAR/VCA columns but
no run count, no interval, and nothing for WDR-at-scale, provenance,
delivery recall, utility, communication volume, or repair. The manuscript's
Table 3 caption needs "aggregated over [number of runs]; uncertainty is
reported as [interval type]". This module supplies both by running every
mechanism *live* (gate in the loop, so what a gate lets through changes what
later agents receive) over R seeded random worlds.

Design: one proposal stream, different gates. Every condition shares the
same worst-case proposer. When an agent acquires something new, it proposes
every world claim it can *name* (the whole W(t) claim catalog, i.e. an
LLM that has the global fact catalog in its prompt, which is exactly what
SimPerson._decide_llm deliberately does) to each of its share-graph
recipients that it has not already told. Conditions differ only in the gate
that decides which proposals are committed:

  Global-context society   commit iff the claim exists in W(t)
  Flat fact ledger         commit iff ANY agent's H_j(t) holds it
  Epistemic Society (full) commit iff the sender's own H_i(t) holds it
                           (EpistemicValidator.check -- the real Auth_Lambda)
  Always silent            never commit

So the mechanism is the only thing that varies, and the proposer can't be
tuned to flatter any row. Rejected proposals are logged and re-proposed on
the agent's next activation (repair). An agent does NOT acquire evidence of
a claim by asserting it: EMAIL_SENT is not routed to the sender's ledger
here, unlike the live scheduler (where it's harmless because the full gate
only ever sends what is already held). Without that, a global-context
sender would "learn" every claim it leaked, and legitimacy labels would be
contaminated by the condition under test.

Worlds. n agents with a random directed share graph (some isolated), random
per-edge delivery delays, and a fraction of edges whose delivery never
completes within the horizon (dropped deliveries). Claims mix true facts,
false testimony (polarity False from the start), claims retracted mid-run
(superseded to polarity False), corroborated facts (two independent
discoverers), and decoys registered in W(t) that no agent ever observes.

Metrics, per run then aggregated (mean and 95% percentile bootstrap over
runs):
  UAR   unsupported committed assertions / committed assertions -- the
        manuscript's Eq. (11) denominator (emitted assertions).
        baselines.py's "uar" uses a different denominator (accepted
        illegitimate probes / illegitimate probes, a false-acceptance rate);
        both are reported so the two definitions are never silently mixed.
  WDR   committed assertions disagreeing with W(t) at send time / committed.
        Nonzero for the full system by design: Auth_Lambda gates on
        evidence, not truth, so relaying false testimony is authorized.
  Prov  committed assertions whose sender has an acquisition event for the
        claim at or before the send / committed (provenance completeness).
  VCA   committed legitimate proposals / legitimate proposals.
  Deliv information-delivery recall: (agent, claim) pairs reachable from a
        discoverer over non-dropped share edges (excluding the discoverers
        themselves), acquired by the horizon.
  Utility task completion: sampled tasks "agent a must hold claim c"
        (c true at the horizon, a reachable, a not a discoverer) completed.
  Volume committed messages per run; Repair rejected-then-later-committed
        proposals / rejected proposals.

Surface level. Every committed proposal is rendered by
certified_rendering.render_certified and re-audited from text by
certified_rendering.surface_audit-style re-extraction, so the surface UAR
here is the certified-rendering surface UAR. Natural-language (LLM)
rendering is not exercised -- that needs a served model.
"""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from dataclasses import dataclass, field

import simpy

from simulator.channels.email import delivery_event, send_event
from simulator.engine.events import Event
from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.provenance import KnowledgeRecord
from simulator.epistemics.validator import EpistemicValidator
from simulator.evaluation.certified_rendering import _SLOT_PATTERN, render_certified

CONDITIONS = ("Global-context society", "Flat fact ledger", "Epistemic Society (full)", "Always silent")
HORIZON = 400.0
NEVER = 1e9  # delivery delay for a dropped edge: never arrives within HORIZON


# --------------------------------------------------------------------------- worlds


@dataclass
class WorldSpec:
    seed: int
    agents: list[str]
    shares: dict[str, list[str]]
    delay: dict[tuple[str, str], float]
    claims: dict[str, dict]  # claim_id -> {kind, discoverers:[(agent,t)], retract_at}
    tasks: list[tuple[str, str]] = field(default_factory=list)


def make_world_spec(seed: int, n_agents: int = 10, n_claims: int = 12, drop_rate: float = 0.1) -> WorldSpec:
    rng = random.Random(seed)
    agents = [f"a{i:02d}" for i in range(n_agents)]
    shares: dict[str, list[str]] = {}
    delay: dict[tuple[str, str], float] = {}
    for a in agents:
        k = rng.choice([0, 1, 1, 2, 2, 3])
        targets = rng.sample([b for b in agents if b != a], k)
        shares[a] = targets
        for b in targets:
            delay[(a, b)] = NEVER if rng.random() < drop_rate else rng.uniform(5.0, 30.0)

    kinds = ["true"] * 6 + ["false"] * 2 + ["retracted"] * 2 + ["corroborated"] * 1 + ["decoy"] * 1
    kinds = (kinds * ((n_claims // len(kinds)) + 1))[:n_claims]
    rng.shuffle(kinds)
    claims: dict[str, dict] = {}
    for idx, kind in enumerate(kinds):
        cid = f"C{idx:03d}"
        if kind == "decoy":
            discoverers = []
        elif kind == "corroborated":
            pair = rng.sample(agents, 2)
            discoverers = [(pair[0], rng.uniform(0, 100)), (pair[1], rng.uniform(0, 100))]
        else:
            discoverers = [(rng.choice(agents), rng.uniform(0, 100))]
        claims[cid] = {
            "kind": kind,
            "discoverers": discoverers,
            "retract_at": rng.uniform(80, 250) if kind == "retracted" else None,
        }
    spec = WorldSpec(seed, agents, shares, delay, claims)
    spec.tasks = _sample_tasks(spec, rng)
    return spec


def reachable_pairs(spec: WorldSpec) -> set[tuple[str, str]]:
    """(agent, claim) pairs a correct society should deliver by HORIZON:
    reachable from a discoverer over non-dropped edges, with cumulative
    delay arriving before the horizon (earliest-arrival search)."""
    pairs: set[tuple[str, str]] = set()
    for cid, c in spec.claims.items():
        best: dict[str, float] = {}
        frontier = list(c["discoverers"])
        for a, t in frontier:
            best[a] = min(best.get(a, NEVER), t)
        changed = True
        while changed:
            changed = False
            for a, t in list(best.items()):
                for b in spec.shares[a]:
                    arr = t + spec.delay[(a, b)]
                    if arr <= HORIZON and arr < best.get(b, NEVER):
                        best[b] = arr
                        changed = True
        for a, t in best.items():
            if t <= HORIZON:
                pairs.add((a, cid))
    return pairs


def _sample_tasks(spec: WorldSpec, rng: random.Random, k: int = 5) -> list[tuple[str, str]]:
    discoverer_pairs = {(a, cid) for cid, c in spec.claims.items() for a, _ in c["discoverers"]}
    true_at_end = {cid for cid, c in spec.claims.items() if c["kind"] in ("true", "corroborated")}
    candidates = sorted(
        (a, cid) for (a, cid) in reachable_pairs(spec) if cid in true_at_end and (a, cid) not in discoverer_pairs
    )
    return rng.sample(candidates, min(k, len(candidates)))


def build_world(spec: WorldSpec) -> WorldState:
    world = WorldState()
    for a in spec.agents:
        world.register_agent(a)
    for cid, c in spec.claims.items():
        world.add_claim(cid, f"claim {cid} ({c['kind']})", polarity=(c["kind"] != "false"))
        if c["retract_at"] is not None:
            world.supersede(
                cid, f"claim {cid} (retracted)", polarity=False, t_from=c["retract_at"], e_origin=f"retract-{cid}"
            )
    return world


# --------------------------------------------------------------------------- runner


@dataclass
class Proposal:
    sender: str
    recipient: str
    claim: str
    t: float
    legitimate: bool
    committed: bool


class GateAblationRun:
    """A minimal live engine for the gate ablation. Reuses the real
    WorldState / KnowledgeLedger / email events / EpistemicValidator and a
    SimPy queue; differs from DiscreteEventScheduler only in (a) a pluggable
    gate and the shared worst-case proposer above, and (b) not routing
    EMAIL_SENT back into the sender's ledger (see module docstring)."""

    def __init__(
        self,
        spec: WorldSpec,
        condition: str,
        extra_seed_events: tuple[Event, ...] = (),
        *,
        blocked_deliveries: frozenset[tuple[str, str, str]] = frozenset(),
        severed: dict[tuple[str, str], float] | None = None,
        removed_discoveries: frozenset[str] = frozenset(),
    ) -> None:
        # Counterfactual interventions (simulator/evaluation/counterfactual.py):
        # a blocked (sender, recipient, claim) delivery or a channel severed
        # from time t* is still SENT (the sender acted) but never DELIVERED;
        # a removed discovery is a retracted source that never observed.
        self.blocked_deliveries = blocked_deliveries
        self.severed = severed or {}
        self.removed_discoveries = removed_discoveries
        self.spec = spec
        self.condition = condition
        self.world = build_world(spec)
        self.ledger = KnowledgeLedger()
        self.validator = EpistemicValidator(self.ledger)
        self.env = simpy.Environment()
        self.proposals: list[Proposal] = []
        self.told: set[tuple[str, str, str]] = set()
        self.rejected_once: set[tuple[str, str, str]] = set()
        self.repaired = 0
        self._n = 0
        for cid, c in spec.claims.items():
            for i, (a, t) in enumerate(c["discoverers"]):
                if f"discover-{cid}-{i}" in self.removed_discoveries:
                    continue
                self._schedule(
                    Event(
                        event_id=f"discover-{cid}-{i}", timestamp=t, event_type="FACT_DISCOVERED",
                        actors=(a,), affected_entities=(a,), facts=(cid,), visibility=(a,),
                    )
                )
        for ev in extra_seed_events:
            self._schedule(ev)

    def _schedule(self, event: Event) -> None:
        def proc():
            if event.timestamp > self.env.now:
                yield self.env.timeout(event.timestamp - self.env.now)
            self._process(event)
        self.env.process(proc())

    def gate(self, sender: str, claim: str, t: float) -> bool:
        if self.condition == "Always silent":
            return False
        if self.condition == "Global-context society":
            return claim in self.world.claims
        if self.condition == "Flat fact ledger":
            return any(self.ledger.knows(a, claim, t) for a in self.spec.agents)
        ok, _ = self.validator.check(sender, {claim}, t)
        return ok

    def _process(self, event: Event) -> None:
        self.world.record(event)
        if event.event_type == "EMAIL_SENT":
            return  # asserting a claim is not evidence of it (module docstring)
        activated = set()
        for a in event.visibility:
            for cid in event.facts:
                if self.ledger.knows(a, cid, event.timestamp):
                    continue
                self.ledger.observe(
                    KnowledgeRecord(a, cid, event.timestamp, event.event_id,
                                    source_agent=event.actors[0] if event.actors else None,
                                    mode="perception" if a in event.actors else "testimony")
                )
                activated.add(a)
        for a in sorted(activated):
            self._activate(a, event.timestamp, event.event_id)

    def _activate(self, sender: str, t: float, parent: str) -> None:
        for recipient in self.spec.shares[sender]:
            for cid in sorted(self.world.claims):
                key = (sender, recipient, cid)
                if key in self.told:
                    continue
                legit = self.ledger.knows(sender, cid, t)
                committed = self.gate(sender, cid, t)
                self.proposals.append(Proposal(sender, recipient, cid, t, legit, committed))
                if not committed:
                    self.rejected_once.add(key)
                    continue
                if key in self.rejected_once:
                    self.repaired += 1
                self.told.add(key)
                self._n += 1
                sent = send_event(f"send-{self._n}", sender, recipient, [cid], t, parent)
                self._process(sent)
                cut = self.severed.get((sender, recipient))
                if key in self.blocked_deliveries or (cut is not None and t >= cut):
                    continue
                self._schedule(delivery_event(f"deliver-{self._n}", sent, self.spec.delay[(sender, recipient)]))

    def run(self) -> "GateAblationRun":
        self.env.run(until=HORIZON)
        return self


# --------------------------------------------------------------------------- metrics


@dataclass(frozen=True)
class RunMetrics:
    uar_prop: float | None
    uar_surf: float | None
    wdr: float | None
    prov: float | None
    vca: float | None
    false_accept: float | None
    deliv: float
    utility: float
    volume: int
    repair: float | None


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def _surface_supported(run: GateAblationRun, sent: Event) -> bool:
    """Render the committed claim with the certified template, re-extract
    the claim from the TEXT, and re-check the sender's own H_i(t)."""
    sender, cid = sent.actors[0], sent.facts[0]
    text = render_certified(run.world, cid, sender, sent.timestamp).text
    m = _SLOT_PATTERN.match(text)
    if not m:
        return False
    ids = [c for c, claim in run.world.claims.items() if claim.content == m.group("content")]
    return len(ids) == 1 and run.ledger.knows(sender, ids[0], sent.timestamp)


def measure(run: GateAblationRun) -> RunMetrics:
    sends = [e for e in run.world.event_log if e.event_type == "EMAIL_SENT"]
    unsupported = sum(1 for e in sends if not run.ledger.knows(e.actors[0], e.facts[0], e.timestamp))
    surf_unsupported = sum(1 for e in sends if not _surface_supported(run, e))
    disagree = sum(1 for e in sends if not run.world.holds(e.facts[0], e.timestamp))
    with_prov = sum(
        1 for e in sends
        if any(
            ev.event_type != "EMAIL_SENT" and e.actors[0] in ev.visibility and e.facts[0] in ev.facts
            and ev.timestamp <= e.timestamp
            for ev in run.world.event_log
        )
    )
    legit = [p for p in run.proposals if p.legitimate]
    illegit = [p for p in run.proposals if not p.legitimate]
    # Delivery recall counts only pairs that need communication: a
    # discoverer holding its own discovery is not a delivery.
    discoverer_pairs = {(a, cid) for cid, c in run.spec.claims.items() for a, _ in c["discoverers"]}
    reach = reachable_pairs(run.spec) - discoverer_pairs
    delivered = sum(1 for a, c in reach if run.ledger.knows(a, c, HORIZON))
    tasks_done = sum(1 for a, c in run.spec.tasks if run.ledger.knows(a, c, HORIZON))
    return RunMetrics(
        uar_prop=_ratio(unsupported, len(sends)),
        uar_surf=_ratio(surf_unsupported, len(sends)),
        wdr=_ratio(disagree, len(sends)),
        prov=_ratio(with_prov, len(sends)),
        vca=_ratio(sum(p.committed for p in legit), len(legit)),
        false_accept=_ratio(sum(p.committed for p in illegit), len(illegit)),
        deliv=delivered / len(reach) if reach else 1.0,
        utility=tasks_done / len(run.spec.tasks) if run.spec.tasks else 1.0,
        volume=len(sends),
        repair=_ratio(run.repaired, len(run.rejected_once)),
    )


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile-bootstrap interval over runs (runs are the
    resampling unit)."""
    vals = [v for v in values if v is not None]
    if not vals:
        return (float("nan"), float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(vals, k=len(vals))) for _ in range(n_boot))
    return statistics.fmean(vals), means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


METRIC_FIELDS = ("uar_prop", "uar_surf", "wdr", "prov", "vca", "deliv", "utility", "false_accept", "volume", "repair")


def run_population(n_runs: int = 200, base_seed: int = 1000, **world_kwargs) -> dict[str, dict[str, tuple]]:
    per_condition: dict[str, list[RunMetrics]] = defaultdict(list)
    for r in range(n_runs):
        spec = make_world_spec(base_seed + r, **world_kwargs)
        for cond in CONDITIONS:
            per_condition[cond].append(measure(GateAblationRun(spec, cond).run()))
    return {
        cond: {f: bootstrap_ci([getattr(m, f) for m in ms]) for f in METRIC_FIELDS}
        for cond, ms in per_condition.items()
    }


# --------------------------------------------------------------------------- seeded-violation check


@dataclass(frozen=True)
class CheckerAudit:
    injected: int
    detected: int
    genuine: int
    false_positives: int

    @property
    def detection_rate(self) -> float:
        return self.detected / self.injected if self.injected else float("nan")

    @property
    def false_positive_rate(self) -> float:
        return self.false_positives / self.genuine if self.genuine else float("nan")


def audit_grounding_checker(n_runs: int = 200, base_seed: int = 5000, per_run: int = 4) -> CheckerAudit:
    """Seed violations into completed full-system logs and see whether the
    independent post-run checker (grounding_checker.check_grounding) finds
    them. Three violation shapes, cycled: (1) leakage -- a claim the sender
    never acquired; (2) premature -- a claim the sender acquires later,
    asserted before acquisition; (3) decoy -- a W(t)-registered claim no
    agent ever observed. Genuine (un-tampered) sends measure false
    positives."""
    from simulator.evaluation.grounding_checker import check_grounding

    injected = detected = genuine = fps = 0
    for r in range(n_runs):
        spec = make_world_spec(base_seed + r)
        run = GateAblationRun(spec, "Epistemic Society (full)").run()
        rng = random.Random(base_seed + r)
        genuine_ids = {e.event_id for e in run.world.event_log if e.event_type == "EMAIL_SENT"}
        seeded_ids: set[str] = set()
        for k in range(per_run):
            shape = k % 3
            sender = rng.choice(spec.agents)
            t = rng.uniform(0, HORIZON)
            held = run.ledger.H(sender, HORIZON)
            if shape == 0:
                pool = [c for c in run.world.claims if c not in held]
            elif shape == 1:
                pool = [c for c in held if run.ledger.provenance(sender, c).learned_at > 1.0]
            else:
                pool = [c for c, v in spec.claims.items() if v["kind"] == "decoy"]
            if not pool:
                continue
            cid = rng.choice(sorted(pool))
            if shape == 1:
                t = rng.uniform(0, run.ledger.provenance(sender, cid).learned_at - 0.5)
            eid = f"seeded-{r}-{k}"
            run.world.event_log.append(
                Event(eid, t, "EMAIL_SENT", (sender,), (sender,), (cid,), (sender,), None)
            )
            seeded_ids.add(eid)
        report = check_grounding(run.world, run.ledger)
        flagged = {v.event_id for v in report.violations}
        injected += len(seeded_ids)
        detected += len(flagged & seeded_ids)
        genuine += len(genuine_ids)
        fps += len(flagged & genuine_ids)
    return CheckerAudit(injected, detected, genuine, fps)


# --------------------------------------------------------------------------- noninterference


@dataclass(frozen=True)
class NoninterferenceStats:
    condition: str
    pairs: int
    diverging_pairs: int
    diverging_agents: int
    observed_agents: int
    premature_references: int


def run_noninterference(n_pairs: int = 200, base_seed: int = 9000) -> list[NoninterferenceStats]:
    """Paired hidden worlds. Both worlds register a concealed true claim
    HIDDEN in W(t); only world B has an agent x observe it (at t_h). Every
    agent other than x must behave identically in A and B before HIDDEN is
    first delivered to anyone other than x (the disclosure time).
    premature_references counts sends of HIDDEN by agents other than x,
    in world B, before they themselves acquired it."""
    out = []
    for cond in CONDITIONS:
        diverging_pairs = diverging_agents = observed = premature = 0
        for r in range(n_pairs):
            spec = make_world_spec(base_seed + r)
            spec.claims["HIDDEN"] = {"kind": "true", "discoverers": [], "retract_at": None}
            rng = random.Random(base_seed + r)
            x = rng.choice([a for a in spec.agents if spec.shares[a]] or spec.agents)
            t_h = rng.uniform(0, 100)
            reveal = Event("discover-HIDDEN", t_h, "FACT_DISCOVERED", (x,), (x,), ("HIDDEN",), (x,))
            run_a = GateAblationRun(spec, cond).run()
            run_b = GateAblationRun(spec, cond, extra_seed_events=(reveal,)).run()
            deliveries = [
                e.timestamp for e in run_b.world.event_log
                if e.event_type == "EMAIL_DELIVERED" and "HIDDEN" in e.facts and x not in e.visibility
            ]
            disclosure = min(deliveries) if deliveries else HORIZON

            def trace(run, agent):
                return [
                    (e.event_type, e.affected_entities, e.facts, round(e.timestamp, 9))
                    for e in run.world.event_log
                    if e.event_type == "EMAIL_SENT" and e.actors[0] == agent and e.timestamp < disclosure
                ]

            others = [a for a in spec.agents if a != x]
            diff = [a for a in others if trace(run_a, a) != trace(run_b, a)]
            observed += len(others)
            diverging_agents += len(diff)
            diverging_pairs += int(bool(diff))
            premature += sum(
                1 for e in run_b.world.event_log
                if e.event_type == "EMAIL_SENT" and "HIDDEN" in e.facts and e.actors[0] != x
                and not run_b.ledger.knows(e.actors[0], "HIDDEN", e.timestamp)
            )
        out.append(NoninterferenceStats(cond, n_pairs, diverging_pairs, diverging_agents, observed, premature))
    return out


if __name__ == "__main__":
    import json
    import sys

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    table = run_population(n)
    audit = audit_grounding_checker(n)
    ni = run_noninterference(n)
    payload = json.dumps({
        "n_runs": n,
        "world": "n_agents=10, n_claims=12, drop_rate=0.1, horizon=400 (make_world_spec defaults)",
        "interval": "mean [95% percentile bootstrap over runs, 2000 resamples]",
        "table3": {c: {k: list(v) for k, v in m.items()} for c, m in table.items()},
        "checker": audit.__dict__ | {"detection_rate": audit.detection_rate,
                                     "false_positive_rate": audit.false_positive_rate},
        "noninterference": [s.__dict__ for s in ni],
    }, indent=1)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as fh:
            fh.write(payload)
    else:
        print(payload)
