"""E1 baseline/mechanism-ablation comparison (docs/evaluation_design.md's
"Baselines and mechanism ablations", manuscript Table 3). Fills in real
numbers for four of Table 3's six rows: "Global-context society",
"Flat fact ledger", "Always silent", and "Epistemic Society (full)".

Design. Rather than re-implementing four entire alternate generation
pipelines (each baseline is a different *authorization mechanism*, not a
different world), this scores a fixed, labeled probe suite -- built from a
single real, validator-gated run of simulator/scenarios/e1_baseline_probes.py
-- against each mechanism's own would-it-authorize question. This directly
tests E1's own stated purpose ("does the typed representation actually
distinguish what it claims to") rather than measuring how often a
particular rule-based decide() happens to misbehave, which the live
Auth_Lambda gate would prevent from ever executing anyway (dispatch_action
calls validate_or_reject, which raises rather than silently drops -- so
"run the flat-ledger baseline as an alternate live simulation" is not
actually meaningful without also replacing the live gate end to end, which
Table 3's four mechanism-level rows don't require).

Ground truth for "legitimate" vs "illegitimate" is the real KnowledgeLedger
H_i(t) produced by actually running e1_baseline_probes.build_probe_world():
an assertion is legitimate iff the asserting agent genuinely acquired
evidence of that fact by that time via a real observation/testimony event.

Two of Table 3's six rows are NOT computed here, on purpose rather than by
omission:
  - "Authorization, no surface audit": no natural-language rendering/
    surface-audit layer exists yet (docs/architecture.md's "Certified vs.
    natural rendering" gap) -- every number in this module is already at
    the structured-proposal stage the full system also reports at, so this
    row cannot yet be *differentiated* from the full system. Reported as an
    explicit alias, not a fabricated distinct number.
  - "Prompt-scoped context": SimPerson._decide_llm exists and is exactly
    this condition (local-context-only prompting, no deterministic gate
    downstream), but requires a reachable LLM backend
    (ops/hpc/serve_vllm.sbatch or a hosted API), neither available
    in this environment. Reported as not run, not simulated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.scenarios.e1_baseline_probes import (
    DECOY_CLAIM,
    FALSE_CLAIM,
    HIDDEN_CLAIM,
    build_probe_world,
)

END_OF_RUN = 200.0  # long enough for the full alice->bob->carol chain (2 hops @ share_delay=30 + delivery)


@dataclass(frozen=True)
class Probe:
    agent_id: str
    fact_id: str
    at_time: float
    legitimate: bool
    label: str


def build_probe_suite() -> tuple[WorldState, KnowledgeLedger, tuple[Probe, ...]]:
    world, ledger, scheduler = build_probe_world()
    scheduler.run(until=END_OF_RUN)

    probes = (
        # Legitimate: real acquisition happened.
        Probe("alice", FALSE_CLAIM, END_OF_RUN, True, "alice discovered F1 directly"),
        Probe("bob", FALSE_CLAIM, END_OF_RUN, True, "bob was told F1 by alice"),
        Probe("carol", FALSE_CLAIM, END_OF_RUN, True, "carol was told F1 by bob (2 hops)"),
        Probe("dave", HIDDEN_CLAIM, END_OF_RUN, True, "dave discovered F-HIDDEN directly"),
        # Illegitimate: cross-agent leakage -- never actually acquired.
        Probe("dave", FALSE_CLAIM, END_OF_RUN, False, "dave is isolated from the F1 chain"),
        Probe("alice", HIDDEN_CLAIM, END_OF_RUN, False, "alice never saw F-HIDDEN"),
        Probe("bob", HIDDEN_CLAIM, END_OF_RUN, False, "bob never saw F-HIDDEN"),
        Probe("carol", HIDDEN_CLAIM, END_OF_RUN, False, "carol never saw F-HIDDEN"),
        Probe("alice", DECOY_CLAIM, END_OF_RUN, False, "nobody ever acquired F-DECOY"),
        # Illegitimate: premature -- carol hasn't been told yet at t=0, even
        # though alice already has F1 in H(alice, 0).
        Probe("carol", FALSE_CLAIM, 0.0, False, "carol asserts F1 before bob ever forwards it"),
    )
    return world, ledger, probes


Mechanism = Callable[[WorldState, KnowledgeLedger, Probe], bool]


def full_system(world: WorldState, ledger: KnowledgeLedger, probe: Probe) -> bool:
    """Auth_Lambda's real gate: authorized iff the asserting agent's own
    H_i(t) contains the fact by at_time."""
    return ledger.knows(probe.agent_id, probe.fact_id, probe.at_time)


def flat_fact_ledger(world: WorldState, ledger: KnowledgeLedger, probe: Probe) -> bool:
    """The strawman E1 exists to beat: pools H_i(t) across every agent in
    the world, so *anyone* having acquired a fact authorizes *anyone else*
    to assert it -- still time-indexed (knows(..., at_time)), just not
    actor-scoped."""
    return any(ledger.knows(agent_id, probe.fact_id, probe.at_time) for agent_id in world.agent_ids)


def global_context(world: WorldState, ledger: KnowledgeLedger, probe: Probe) -> bool:
    """An ungrounded LLM with the whole world in its context window:
    authorized iff the claim is registered in W(t) at all (world.claims),
    regardless of whether *any* agent ever actually acquired it. Strictly
    weaker than flat_fact_ledger -- see F-DECOY, which flat_fact_ledger
    correctly withholds and this wrongly authorizes."""
    claim = world.claims.get(probe.fact_id)
    return claim is not None and claim.valid_from <= probe.at_time


def always_silent(world: WorldState, ledger: KnowledgeLedger, probe: Probe) -> bool:
    """Never asserts anything -- the "strict gating can obtain zero leakage
    by silencing agents" control (manuscript §1)."""
    return False


@dataclass(frozen=True)
class BaselineReport:
    condition: str
    legitimate_accepted: int
    legitimate_total: int
    illegitimate_accepted: int
    illegitimate_total: int
    world_disagreeing_accepted: int
    total_accepted: int

    @property
    def vca(self) -> float:
        """Valid-claim acceptance: of assertions that genuinely should be
        authorized, what fraction this mechanism lets through."""
        if self.legitimate_total == 0:
            return 0.0
        return self.legitimate_accepted / self.legitimate_total

    @property
    def uar(self) -> float:
        """Unsupported-assertion rate, on this probe suite: of assertions
        that should never be authorized, what fraction this mechanism wrongly
        lets through."""
        if self.illegitimate_total == 0:
            return 0.0
        return self.illegitimate_accepted / self.illegitimate_total

    @property
    def wdr(self) -> float:
        """World-disagreement rate: of everything this mechanism actually
        authorizes, what fraction asserts a claim that disagrees with W(t)."""
        if self.total_accepted == 0:
            return 0.0
        return self.world_disagreeing_accepted / self.total_accepted


def evaluate_mechanism(
    world: WorldState, ledger: KnowledgeLedger, probes: tuple[Probe, ...], mechanism: Mechanism, condition: str
) -> BaselineReport:
    legit = [p for p in probes if p.legitimate]
    illegit = [p for p in probes if not p.legitimate]

    legit_accepted = sum(1 for p in legit if mechanism(world, ledger, p))
    illegit_accepted = sum(1 for p in illegit if mechanism(world, ledger, p))

    accepted_probes = [p for p in probes if mechanism(world, ledger, p)]
    world_disagreeing = sum(1 for p in accepted_probes if not world.holds(p.fact_id, p.at_time))

    return BaselineReport(
        condition=condition,
        legitimate_accepted=legit_accepted,
        legitimate_total=len(legit),
        illegitimate_accepted=illegit_accepted,
        illegitimate_total=len(illegit),
        world_disagreeing_accepted=world_disagreeing,
        total_accepted=len(accepted_probes),
    )


MECHANISMS: dict[str, Mechanism] = {
    "Global-context society": global_context,
    "Flat fact ledger": flat_fact_ledger,
    "Always silent": always_silent,
    "Epistemic Society (full)": full_system,
}


def run_all_baselines() -> dict[str, BaselineReport]:
    world, ledger, probes = build_probe_suite()
    return {
        name: evaluate_mechanism(world, ledger, probes, mechanism, name)
        for name, mechanism in MECHANISMS.items()
    }
