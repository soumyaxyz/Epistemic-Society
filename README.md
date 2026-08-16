# WhoKnewWhat-When

An epistemically grounded communication simulator: a multi-agent discrete-event simulation that generates synthetic organizational communication (starting with email) while maintaining exact, queryable ground truth for **who knew what, and when they learned it**.

This is Paper 1 of a two-paper research program. Paper 2 (adversarial PKG disclosure — [`Personal-Knowlege-Graph-Sharing`](../Personal-Knowlege-Graph-Sharing)) consumes this simulator's output; it is not part of this repo.

## The core idea

Most LLM-driven social/organizational simulators either let the model invent facts freely (no ground truth) or track only *organizational* event ground truth (who did what, not who *knew* what). This simulator adds the missing layer: every agent has a time-indexed knowledge state `K_i(t)`, mechanically distinct from the agent's own (LLM-driven) memory, and every claim an agent makes in a message is validated against that state before it's allowed to happen.

```
World events -> per-agent observations -> K_i(t) ledger -> agent decides -> EpistemicValidator gates the claim -> message
```

The `EpistemicValidator` is the actual guarantee: an agent can never claim a fact it wasn't exposed to, whether its decision came from a hardcoded rule or a real LLM. Full design: [`docs/architecture.md`](docs/architecture.md).

## Architecture at a glance

Built on two vendored, pinned-commit open-source projects rather than reimplemented from scratch — the novel part is the epistemic layer, not agent personas or event logging:

- **[TinyTroupe](https://github.com/microsoft/TinyTroupe)** (Microsoft, MIT) — persona-driven agents. `SimPerson` subclasses `TinyPerson`.
- **[OrgForge](https://github.com/aeriesec/orgforge)** (MIT) — deterministic event/world-state philosophy (architectural reference; not yet directly integrated as code).
- **Everything under `simulator/`** — ours: the discrete-event scheduler (SimPy-backed), `WorldState`/`Event`, the `KnowledgeLedger` materializing `K_i(t)`, `EpistemicValidator`, the email channel, and tracked-agent export.

```
simulator/
  agents/       SimPerson — rule-based and LLM-backed decision policies
  engine/       WorldState, Event, DiscreteEventScheduler (SimPy)
  epistemics/   KnowledgeLedger (K_i(t)), KnowledgeRecord (provenance), EpistemicValidator
  channels/     email send/delivery
  tracking/     tracked-agent export (D_observable vs. G_ground_truth)
  scenarios/    runnable scenarios (smoke_test.py)
vendor/         pinned TinyTroupe + OrgForge submodules
ops/hpc/ Slurm job scripts for serving an LLM via vLLM
docs/           design docs — start with docs/architecture.md
data/raw/       calibration corpora (Enron, Apache) — gitignored, see docs/dataset_audit.md
```

## Status

Tracked in the root [`PLAN.md`](../PLAN.md) (cross-repo) and this repo's [`docs/`](docs/). As of the last update: dataset audit and prior-work reading done (Phase 1–2); the deterministic engine skeleton, epistemic layer, and LLM-backed policy are built and verified (Phase 3 steps 0, 1, 4); scaling to a larger scenario and a standalone grounding checker (steps 2–3) and the PKG-reconstruction baseline (step 5) are next.

## Running it

### Rule-based (fully local, no GPU, no LLM)

```bash
python -m simulator.scenarios.smoke_test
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

- [`docs/architecture.md`](docs/architecture.md) — the system design, what's built vs. planned, local dev setup
- [`docs/evaluation_design.md`](docs/evaluation_design.md) — the four-layer evaluation plan for the paper
- [`docs/dataset_audit.md`](docs/dataset_audit.md) — calibration corpora (Enron, Apache): what they're for and why
- [`docs/persona_distillation_plan.md`](docs/persona_distillation_plan.md) — optional/deferred persona-richness pipeline
- [`docs/hpc_infrastructure.md`](docs/hpc_infrastructure.md) — HPC cluster access, storage rules, model-serving plan
- [`docs/papers/`](docs/papers/) — notes on OrgForge and TinyTroupe (the two vendored dependencies)
- [`handoff.md`](handoff.md) — full research handoff: how the design evolved, what was ruled out and why

## License note

`vendor/tinytroupe` and `vendor/orgforge` are pinned git submodules of their respective upstream MIT-licensed projects, not copies — see each project's own repository for its license text. Code under `simulator/`, `tests/`, and `ops/` in this repo is original.
