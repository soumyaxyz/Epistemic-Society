"""E7 counterfactual correctness (manuscript §5.3, §6.3, Table 5).

Paired runs share an identical world and policy, then diverge by one
intervention at time t*:
  drop     one specific delivery never arrives
  sever    a channel (sender -> recipient) delivers nothing sent at or after t*
  retract  one discovery (a source's observation) never happens

Each pair is run live on the full Auth_Lambda gate (e1_population's
GateAblationRun). The factual run's log is the only input to the
predictors; the counterfactual run is the ground truth they are scored
against.

Targets, all against complete simulator ground truth:

1. Counterfactual descendants. The set of factual events that do not occur
   identically (same type, actors, recipients, claims, timestamp) in the
   counterfactual run -- removed or retimed. Two predictors:
     - Temporal baseline: every factual event at or after t* changes. This
       is what an event log without actor-scoped acquisition state supports:
       it knows when the intervention happened, not who depended on it.
     - Full system: re-propagate first-acquisition times over the factual
       run's own provenance (who acquired what from which delivery, with
       observed delays), with the intervened supports removed, and re-derive
       every send/delivery time. Uses only the factual log.
   Scored by F1 over the changed-event set.

2. First-divergence time. Actual: the earliest timestamp of any event in
   the symmetric difference between factual and counterfactual logs.
   Temporal baseline predicts t*; full system predicts the earliest event
   its re-propagation changes. Scored by mean absolute error, over pairs
   where any divergence occurs.

3. Knowledge loss and independent-support survival. Which (agent, claim)
   acquisitions held at the horizon in the factual run are gone in the
   counterfactual. Single-parent baseline: every acquisition whose FIRST
   recorded source descends from the intervened event (KnowledgeRecord's
   single source_event chain) is lost. Full system: invalidate the
   intervened observations in a multi-parent ProvenanceGraph and ask
   has_live_support. Scored by F1; survival is also reported directly, as
   the fraction of acquisitions whose first source was cut but that the
   counterfactual run still holds.

4. Pre-intervention mismatches. Events strictly before t* that differ
   between the paired runs -- must be 0 for a deterministic engine.
"""

from __future__ import annotations

import heapq
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass

from simulator.engine.events import Event
from simulator.epistemics.provenance_graph import ProvenanceGraph
from simulator.evaluation.e1_population import (
    HORIZON,
    GateAblationRun,
    WorldSpec,
    bootstrap_ci,
    make_world_spec,
)

FULL = "Epistemic Society (full)"
INTERVENTIONS = ("drop", "sever", "retract")


def _key(e: Event) -> tuple:
    return (e.event_type, e.actors, e.affected_entities, e.facts, round(e.timestamp, 6))


@dataclass(frozen=True)
class Intervention:
    kind: str
    t_star: float
    blocked: frozenset = frozenset()
    severed: tuple = ()  # ((sender, recipient), t*)
    removed: frozenset = frozenset()


def choose_intervention(run: GateAblationRun, rng: random.Random, kind: str) -> Intervention | None:
    log = run.world.event_log
    deliveries = [e for e in log if e.event_type == "EMAIL_DELIVERED"]
    if kind == "drop":
        if not deliveries:
            return None
        d = rng.choice(deliveries)
        return Intervention("drop", d.timestamp, blocked=frozenset({(d.actors[0], d.affected_entities[0], d.facts[0])}))
    if kind == "sever":
        sends = [e for e in log if e.event_type == "EMAIL_SENT"]
        if not sends:
            return None
        s = rng.choice(sends)
        return Intervention("sever", s.timestamp, severed=((s.actors[0], s.affected_entities[0]), s.timestamp))
    discoveries = [e for e in log if e.event_type == "FACT_DISCOVERED"]
    if not discoveries:
        return None
    d = rng.choice(discoveries)
    return Intervention("retract", d.timestamp, removed=frozenset({d.event_id}))


def run_counterfactual(spec: WorldSpec, iv: Intervention) -> GateAblationRun:
    severed = {iv.severed[0]: iv.severed[1]} if iv.severed else None
    return GateAblationRun(
        spec, FULL, blocked_deliveries=iv.blocked, severed=severed, removed_discoveries=iv.removed
    ).run()


def _intervened(e: Event, iv: Intervention, send_time: dict[str, float]) -> bool:
    """Is this factual event one the intervention removes outright?"""
    if e.event_type == "FACT_DISCOVERED":
        return e.event_id in iv.removed
    if e.event_type != "EMAIL_DELIVERED":
        return False
    edge = (e.actors[0], e.affected_entities[0])
    if (edge[0], edge[1], e.facts[0]) in iv.blocked:
        return True
    if iv.severed and iv.severed[0] == edge and send_time[e.causal_parent] >= iv.severed[1]:
        return True
    return False


def predict_full(factual: GateAblationRun, iv: Intervention) -> list[tuple]:
    """Re-derive the counterfactual log from the factual log alone:
    first-acquisition times by earliest-arrival over the observed delivery
    edges, minus the intervened supports; sends at the sender's new
    acquisition time; deliveries after the observed delay."""
    log = factual.world.event_log
    send_by_id = {e.event_id: e for e in log if e.event_type == "EMAIL_SENT"}
    send_time = {eid: e.timestamp for eid, e in send_by_id.items()}
    delay: dict[tuple[str, str], float] = {}
    for e in log:
        if e.event_type == "EMAIL_DELIVERED":
            s = send_by_id[e.causal_parent]
            delay[(s.actors[0], s.affected_entities[0])] = e.timestamp - s.timestamp
    sends_by_sender_claim: dict[tuple[str, str], list[Event]] = defaultdict(list)
    for s in send_by_id.values():
        sends_by_sender_claim[(s.actors[0], s.facts[0])].append(s)

    acq: dict[tuple[str, str], float] = {}
    heap: list[tuple[float, str, str]] = []
    out: list[tuple] = []
    for e in log:
        if e.event_type == "FACT_DISCOVERED" and e.event_id not in iv.removed:
            out.append(_key(e))
            heapq.heappush(heap, (e.timestamp, e.actors[0], e.facts[0]))
    while heap:
        t, a, c = heapq.heappop(heap)
        if (a, c) in acq:
            continue
        acq[(a, c)] = t
        for s in sends_by_sender_claim.get((a, c), []):
            b = s.affected_entities[0]
            out.append(("EMAIL_SENT", (a,), (b,), (c,), round(t, 6)))
            if (a, b, c) in iv.blocked:
                continue
            if iv.severed and iv.severed[0] == (a, b) and t >= iv.severed[1]:
                continue
            if (a, b) not in delay:
                continue  # never delivered within the horizon in the factual run
            arr = t + delay[(a, b)]
            if arr <= HORIZON:
                out.append(("EMAIL_DELIVERED", (a,), (b,), (c,), round(arr, 6)))
                heapq.heappush(heap, (arr, b, c))
    return out


def _changed(factual_keys: list[tuple], other_keys: list[tuple]) -> Counter:
    return Counter(factual_keys) - Counter(other_keys)


def _f1(pred: set, true: set) -> float:
    if not pred and not true:
        return 1.0
    tp = len(pred & true)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(true)
    return 2 * p * r / (p + r)


def _precision(pred: set, true: set) -> float | None:
    return len(pred & true) / len(pred) if pred else None


def _provenance_graph(run: GateAblationRun) -> ProvenanceGraph:
    """Multi-parent DAG: discovery obs -> acq; sender acq -> send obs ->
    delivery obs -> recipient acq. Every delivering event is a parent, not
    only the first (KnowledgeLedger dedups to first acquisition)."""
    g = ProvenanceGraph()
    nodes: set[str] = set()

    def node(nid: str, kind: str) -> str:
        if nid not in nodes:
            g.add_node(nid, kind)  # type: ignore[arg-type]
            nodes.add(nid)
        return nid

    for e in run.world.event_log:
        obs = node(f"obs:{e.event_id}", "observation")
        if e.event_type == "EMAIL_SENT":
            g.add_edge("supported", node(f"acq:{e.actors[0]}:{e.facts[0]}", "acquisition"), obs)
        elif e.event_type == "EMAIL_DELIVERED":
            g.add_edge("delivered", node(f"obs:{e.causal_parent}", "observation"), obs)
        if e.event_type in ("FACT_DISCOVERED", "EMAIL_DELIVERED"):
            for a in e.visibility:
                g.add_edge("observed", obs, node(f"acq:{a}:{e.facts[0]}", "acquisition"))
    return g


@dataclass(frozen=True)
class PairResult:
    kind: str
    pre_mismatches: int
    f1_temporal: float
    f1_full: float
    precision_temporal: float | None
    precision_full: float | None
    div_actual: float | None
    div_temporal: float
    div_full: float | None
    loss_f1_single_parent: float
    loss_f1_provenance: float
    cut_first_source: int
    survived: int
    survival_predicted_correctly: int


def evaluate_pair(spec: WorldSpec, iv: Intervention, factual: GateAblationRun) -> PairResult:
    cf = run_counterfactual(spec, iv)
    fk = [_key(e) for e in factual.world.event_log]
    ck = [_key(e) for e in cf.world.event_log]

    t_star = round(iv.t_star, 6)  # keys carry rounded timestamps; compare like with like
    pre_f = Counter(k for k in fk if k[4] < t_star)
    pre_c = Counter(k for k in ck if k[4] < t_star)
    pre = sum(((pre_f - pre_c) + (pre_c - pre_f)).values())

    true_changed = set(_changed(fk, ck))
    temporal = {k for k in fk if k[4] >= round(iv.t_star, 6)}
    pk = predict_full(factual, iv)
    full = set(_changed(fk, pk))

    sym = (Counter(fk) - Counter(ck)) + (Counter(ck) - Counter(fk))
    div_actual = min((k[4] for k in sym), default=None)
    psym = (Counter(fk) - Counter(pk)) + (Counter(pk) - Counter(fk))
    div_full = min((k[4] for k in psym), default=None)

    # Knowledge loss at the horizon.
    send_time = {e.event_id: e.timestamp for e in factual.world.event_log if e.event_type == "EMAIL_SENT"}
    held_f = {(a, c) for a in spec.agents for c in factual.world.claims if factual.ledger.knows(a, c, HORIZON)}
    held_c = {(a, c) for a, c in held_f if cf.ledger.knows(a, c, HORIZON)}
    lost = held_f - held_c

    intervened_ids = {e.event_id for e in factual.world.event_log if _intervened(e, iv, send_time)}
    parent = {e.event_id: e.causal_parent for e in factual.world.event_log}
    first_src = {(a, c): factual.ledger.provenance(a, c).source_event for a, c in held_f}

    # Single-parent baseline: the acquisition's first-source chain, followed
    # up through causal_parent and through each sender's own first source.
    def descends(eid: str | None, seen: frozenset = frozenset()) -> bool:
        while eid is not None and eid not in seen:
            if eid in intervened_ids:
                return True
            seen = seen | {eid}
            ev_parent = parent.get(eid)
            if eid.startswith("send-"):
                ev = next(e for e in factual.world.event_log if e.event_id == eid)
                src = first_src.get((ev.actors[0], ev.facts[0]))
                if src is not None and descends(src, seen):
                    return True
            eid = ev_parent
        return False

    pred_single = {ac for ac, src in first_src.items() if descends(src)}
    g = _provenance_graph(factual)
    for eid in intervened_ids:
        g.invalidate(f"obs:{eid}")
    pred_prov = {(a, c) for a, c in held_f if not g.has_live_support(f"acq:{a}:{c}")}

    cut = {ac for ac in held_f if first_src[ac] in intervened_ids or ac in pred_single}
    survived = {ac for ac in cut if ac in held_c}
    correct = sum(1 for ac in cut if (ac in pred_prov) == (ac in lost))

    return PairResult(
        kind=iv.kind,
        pre_mismatches=pre,
        f1_temporal=_f1(temporal, true_changed),
        f1_full=_f1(full, true_changed),
        precision_temporal=_precision(temporal, true_changed),
        precision_full=_precision(full, true_changed),
        div_actual=div_actual,
        div_temporal=iv.t_star,
        div_full=div_full,
        loss_f1_single_parent=_f1(pred_single, lost),
        loss_f1_provenance=_f1(pred_prov, lost),
        cut_first_source=len(cut),
        survived=len(survived),
        survival_predicted_correctly=correct,
    )


def run_counterfactual_suite(n_pairs: int = 500, base_seed: int = 20000) -> dict:
    results: list[PairResult] = []
    for r in range(n_pairs):
        spec = make_world_spec(base_seed + r)
        rng = random.Random(base_seed + r)
        factual = GateAblationRun(spec, FULL).run()
        iv = choose_intervention(factual, rng, INTERVENTIONS[r % len(INTERVENTIONS)])
        if iv is None:
            continue
        results.append(evaluate_pair(spec, iv, factual))

    diverged = [p for p in results if p.div_actual is not None]
    mae_temporal = [abs(p.div_temporal - p.div_actual) for p in diverged]
    mae_full = [abs((p.div_full if p.div_full is not None else HORIZON) - p.div_actual) for p in diverged]
    cut = sum(p.cut_first_source for p in results)
    return {
        "pairs": len(results),
        "by_kind": dict(Counter(p.kind for p in results)),
        "diverged_pairs": len(diverged),
        "pre_intervention_mismatches": sum(p.pre_mismatches for p in results),
        "descendant_f1": {
            "temporal": bootstrap_ci([p.f1_temporal for p in results]),
            "full": bootstrap_ci([p.f1_full for p in results]),
            "difference": bootstrap_ci([p.f1_full - p.f1_temporal for p in results]),
        },
        "descendant_precision": {
            "temporal": bootstrap_ci([p.precision_temporal for p in results]),
            "full": bootstrap_ci([p.precision_full for p in results]),
        },
        "first_divergence_mae": {
            "temporal": bootstrap_ci(mae_temporal),
            "full": bootstrap_ci(mae_full),
            "difference": bootstrap_ci([f - t for f, t in zip(mae_full, mae_temporal)]),
        },
        "knowledge_loss_f1": {
            "single_parent": bootstrap_ci([p.loss_f1_single_parent for p in results]),
            "provenance": bootstrap_ci([p.loss_f1_provenance for p in results]),
        },
        "independent_support": {
            "acquisitions_with_first_source_cut": cut,
            "survived_in_counterfactual": sum(p.survived for p in results),
            "survival_rate": (sum(p.survived for p in results) / cut) if cut else None,
            "provenance_prediction_accuracy": (
                sum(p.survival_predicted_correctly for p in results) / cut if cut else None
            ),
        },
    }


if __name__ == "__main__":
    import json
    import sys

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    payload = json.dumps({"n_pairs_requested": n, **run_counterfactual_suite(n)}, indent=1, default=list)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as fh:
            fh.write(payload)
    else:
        print(payload)
