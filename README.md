# Epistemic Society

*Who knew what, when?* — a discrete-event simulator for societies of people, institutions, services, and automated systems, built so that every communicative act stays auditable against evidence actually available to its speaker.

This is Paper 1 of a two-paper research program. Paper 2 (adversarial PKG disclosure — [`Personal-Knowlege-Graph-Sharing`](../Personal-Knowlege-Graph-Sharing)) consumes this simulator's output; it is not part of this repo.

## The goal

**An Enron-equivalent corpus, on demand, for a setting of our choosing.** Given a scenario (organizations, roles, population, timeline, events), the simulator generates per-person mailboxes of realistic natural-language email at Enron-like scale and texture, together with what no real corpus has: the exact hidden ground truth of who knew what, when, and from whom. Paper 2 consumes these corpora. Full specification, acceptance criteria, and the current gap: [`docs/architecture.md` Part 0](docs/architecture.md#part-0--product-goal-an-enron-equivalent-corpus-on-demand).

## The core idea

Most LLM-driven social/organizational simulators either let the model invent facts freely (no ground truth) or track only *organizational* event ground truth (who did what, not who *knew* what). This simulator adds the missing layer: every claim in the world is a structured, versioned fact; every agent has a time-indexed acquisition history of what it was actually exposed to; and every claim an agent makes in a message is authorized against that history — never against the simulator's own omniscient state — before it's allowed to happen.

```
World claims (versioned) -> per-agent observations -> H_i(t) acquisition / B_i(t) belief -> agent decides -> Auth_Lambda gates the claim -> message
```

`EpistemicValidator` (implementing `Auth_Λ`) is the actual guarantee: an agent can never assert a claim outside what it acquired or actively believes, whether its decision came from a hardcoded rule or a real LLM. Full design and current build-vs-target status: [`docs/architecture.md`](docs/architecture.md).

## Architecture at a glance

Built on one vendored, pinned-commit open-source project rather than reimplemented from scratch — the novel part is the epistemic layer, not agent personas:

- **[TinyTroupe](https://github.com/microsoft/TinyTroupe)** (Microsoft, MIT) — persona-driven agents. `SimPerson` subclasses `TinyPerson` directly.
- **[OrgForge](https://github.com/aeriesec/orgforge)** (MIT) — cited baseline for deterministic event/world-state design (vendored, pinned, not integrated as code — see `docs/architecture.md` Part 3 for why).
- **Everything under `simulator/`** — ours.

```
simulator/
  agents/        SimPerson — rule-based and LLM-backed decision policies
  engine/        WorldState (Fluent/Claim, W,t|=c), Event, DiscreteEventScheduler (SimPy),
                 GameMaster (scoped exogenous-event origination), Trigger (condition/effect,
                 A_automated's basis), Organization (container for A_institution/A_service)
  epistemics/    KnowledgeLedger (H_i(t) raw acquisition / K_i*(t) derived factive),
                 BeliefLedger (B_i(t)), CommitmentLedger (C_i(t) operational state),
                 ProvenanceGraph (typed multi-parent DAG), EpistemicValidator (Auth_Lambda)
  channels/      email send/delivery
  tracking/      tracked-agent export (D_observable vs. G_ground_truth)
  scenarios/     runnable scenarios (smoke_test.py, small_org.py, heterogeneous_actors.py,
                 e1_epistemic_cases.py, e2_institutional_actors.py)
  evaluation/    grounding checker, plus E1/E2/E5/E7 primary-metric harnesses (epistemic_semantics.py,
                 noninterference.py, institutional_actors.py, institutional_workflow.py,
                 provenance_correctness.py)
calibration/     persona distillation pipeline (schema.py, parse_enron.py, parse_apache.py built;
                 role resolution / stylometry / RAG / LoRA steps not yet — docs/persona_distillation_plan.md)
vendor/          pinned TinyTroupe + OrgForge submodules
ops/hpc/  Slurm job scripts for serving an LLM via vLLM
docs/            design docs — start with docs/architecture.md
data/raw/        calibration corpora (Enron, Apache) — gitignored, see docs/dataset_audit.md
```

## Status

Tracked in the root [`PLAN.md`](../PLAN.md) (cross-repo) and this repo's [`docs/`](docs/), both reconciled against the manuscript's dual-validity revision (`manuscript/Generation/main.tex`).

- **Done:** dataset audit and prior-work reading (Phase 1–2); the deterministic engine skeleton, epistemic layer, and LLM-backed policy (Phase 3, steps 0–4); the full v2 epistemic-model migration (Phase 4, steps 4.1–4.9) — versioned fluents/claims replacing flat always-true facts, the `H_i(t)`/`K_i^\star(t)` acquisition/factive split, a `B_i(t)` belief ledger, `Auth_Λ` (pluggable per actor-type/speech-act authorization — the manuscript's central novelty claim, replacing one hardcoded rule), a typed multi-parent provenance DAG, a `C_i(t)` operational-state ledger, scoped exogenous-event origination (`GameMaster`), a rendering bug fix so an unparseable LLM disclosure is logged rather than silently dropped, and heterogeneous actor types — `A_institution`/`A_service` as `Organization` (a container, never itself an actor) and `A_automated` as `Trigger` (a thin, `GameMaster`-sibling condition/effect mechanism) plus a bare `actor_type="automated"` identity, both still fully `Auth_Λ`-gated; and the **primary metrics for Phase 6's E1, E2, E5, and E7** (`simulator/evaluation/`) — UAR/WDR and hidden-state noninterference (E1), the institutional-actor guarded-transition/mutated-fault-detection harness (E2), workflow idempotency/provenance-completeness (E5), and provenance-graph "survival of independent support" against a real multi-source scenario (E7) — chosen over Phase 5 first since all four run entirely locally with no corpus/GPU dependency; and Phase 5's first step — corpus preprocessing (`calibration/parse_enron.py`, `calibration/parse_apache.py`, unified `sender/recipients/timestamp/subject/body/thread_id/source_corpus` schema, de-duplicated and thread-resolved) — verified against 500 real messages from each corpus, plus the 12-project corpus expansion (`fetch_apache.py`) and dependency-group resolution (`dependency_groups.py`) that the leakage-safe partition depends on. 121/121 tests passing. Both corpora are staged on HPC cluster scratch rather than locally — see [`docs/dataset_audit.md`](docs/dataset_audit.md).
- **Next:** Phase 5.7 (draw the `D_G-train`/`D_G-dev`/`D_A-train`/`D_final` partition, honouring dependency groups), then role/entity resolution, stylometric extraction, persona cards, behavioral RAG index, and LoRA training data — required for E3/E4, not deferred, and also what E8 needs for its adaptation arms. Partitioning goes first because everything after it fits on data and may only ever see `D_G-train`.
- **Not in scope:** downstream PKG construction/reconstruction. This is a general-purpose communication/epistemic simulator, not a personal-knowledge-graph paper — PKG construction is Paper 2's own agentic contribution, consuming this simulator's tracked-agent output (`D_observable`/`G_ground_truth`).
- **Where the paper actually stands:** see `PLAN.md` (2026-11-08 entry). The epistemic-integrity results (Tables 3, 5, 6) and the realism measurements (Table 4) are in; the corpus-generation capability in Part 0 of `docs/architecture.md` is the main remaining build.

## Running it

### Rule-based (fully local, no GPU, no LLM)

```bash
python -m simulator.scenarios.smoke_test
python -m simulator.scenarios.small_org
python -m pytest tests/ -q
```

Tested in a dedicated conda env (`pkg-sim`, Python 3.11 — TinyTroupe requires >=3.10). See [`docs/architecture.md`](docs/architecture.md#local-development-setup) for exact setup, including a couple of Windows/WSL-specific gotchas (`git config core.longpaths`, pip bootstrapping on an older system Python).

### LLM-backed (needs a running model endpoint)

```bash
python -m simulator.scenarios.smoke_test --llm
```

Requires `OPENAI_BASE_URL` pointed at an OpenAI-compatible chat-completions endpoint (`OPENAI_API_KEY` can be any non-empty string). This project serves open-weight models via vLLM on a university HPC cluster rather than a hosted API — see [`docs/hpc_infrastructure.md`](docs/hpc_infrastructure.md) for the cluster/storage setup and [`ops/hpc/serve_vllm.sbatch`](ops/hpc/serve_vllm.sbatch) for the job script (submit, then SSH-tunnel the served port locally before running with `--llm`; both documented in the script and in `docs/architecture.md`'s step-4 section).

`config.ini` at the repo root points TinyTroupe at whatever model is actually being served, overriding its OpenAI defaults.

## Key docs

- [`docs/architecture.md`](docs/architecture.md) — the system design: target formalism, what's built vs. planned (`[BUILT]`/`[TARGET]` tags throughout), local dev setup
- [`docs/evaluation_design.md`](docs/evaluation_design.md) — the paper's dual-validity experiments (E1–E5, E7–E8; E6 retired — see Phase 3 step 5 in `PLAN.md`), including the adversarial source oracle
- [`docs/dataset_audit.md`](docs/dataset_audit.md) — Enron/Apache learning roles, leakage-safe partitions, and corpus constraints
- [`docs/persona_distillation_plan.md`](docs/persona_distillation_plan.md) — the required behavioral-learning pipeline: archetypes, behavioral RAG, and fine-tuning
- [`docs/hpc_infrastructure.md`](docs/hpc_infrastructure.md) — HPC cluster access, storage rules, model-serving plan
- [`docs/papers/`](docs/papers/) — notes on OrgForge and TinyTroupe (the two vendored dependencies)
- [`handoff.md`](handoff.md) — full research handoff: how the design evolved, what was ruled out and why

## License note

`vendor/tinytroupe` and `vendor/orgforge` are pinned git submodules of their respective upstream MIT-licensed projects, not copies — see each project's own repository for its license text. Code under `simulator/`, `tests/`, and `ops/` in this repo is original.
