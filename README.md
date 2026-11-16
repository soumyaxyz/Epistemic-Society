# Epistemic Society

*Who knew what, when?* Epistemic Society is a simulator that produces institution-scale email together with an exact
who-knew-what answer key: what was true, what each actor acquired, when, through which path, and what each actor was
entitled to assert.

This repository holds the code and results behind the paper. The released engine is tag `engine-v11`, called
**v1.0** in the paper.

## What the simulator does

- **Epistemic model.** The world holds versioned facts. Every knowledge transfer creates an actor-specific acquisition
  record with its source and artifact, on every channel: email, meetings, shift handoffs, a shared workspace, news,
  and word of mouth. Unobserved channels are included. A belief cites evidence, and every claim in a proposed act is
  authorized against the sender's own evidence (`Auth_Λ`) before the act is rendered. Provenance is a typed acyclic
  graph.
- **Reading.** Email is plain text. A recipient scans the inbox, opens a subset, and reads what it opens; the reader
  sees the email and nothing else, and only claims it recovers from the text enter its evidence. Graymail is triaged
  at the scan stage.
- **Society.** Every actor, at any fidelity, has a role crossed with a communication style. A world specifies the K
  tracked people; a cast template generates N untracked high-fidelity and M low-fidelity agents.
- **Institutions as processes.** Organizations are staffed from occupational shares (BLS OEWS). Reusable process
  types, configured per institution type (hospital, university, energy trading), cover meeting series with calendar
  semantics, obligation levels (mandatory, expected, optional), regrets, cancellations, delegation to deputies,
  minutes and action items, and distribution lists. Duties set availability. Nursing and resident rotas run 12-hour
  shifts with handoffs on an unobserved channel, and each absence triggers a coverage request to the off-shift pool.
  Every configured value names its source and evidence level in `docs/evidence/processes.yaml` (E1 measured, E2
  published, E3 author prior).
- **Calibrated behavior.** Activation, response, latency, recipients, and thread engagement (reply continuation and
  reply-all) are fitted on the training partition of Enron and Apache. The response model is a logistic regression,
  and language models only write and read.
- **Writers and readers.** Rule mode uses certified templates. Language-model mode uses any OpenAI-compatible
  endpoint for the writer and reader; a send-time audit checks every email against the sender's evidence and falls
  back to the certified template when regeneration fails.

## Layout

```
simulator/
  engine/        world state, events, scheduler, life loop, calendar, priority
  epistemics/    acquisition ledger H_i(t), beliefs B_i(t), commitments, provenance, Auth_Λ validator
  society/       roles x styles, inbox triage, thread engagement
  institutions/  staffing, process engine, meetings, participation, duties, rota and coverage
  channels/      email and background channels (meetings, calls, chat, news, records)
  scenario/      scenario schema, loader, cast builder, briefs, worlds (scenarios/*.yaml)
  slots/         writer, reader, extractor, and decision-model adapters
  tracking/      corpus and answer-key export
  evaluation/    triangulation, auditors, calibration ablation, counterfactuals
  benchmark/     who-knew-what benchmark items and scoring
  generate.py    command-line entry point
calibration/     Enron and Apache parsing, partitioning, deidentification, model fitting, fitted profiles
tests/           test suite
results/         result files and the scripts that produce them (JSON, manifests, figures)
paper/           figure and table scripts
ops/             scenario-builder inputs for gulfstar_2026
vendor/          TinyTroupe (pinned submodule)
```

## Worlds

| World | Setting | K / N / M |
|---|---|---|
| `meridian_2001_staffed` | Houston energy-trading firm, August 2001, specified to resemble Enron | 50 / 135 / 585 |
| `gulfstar_2026_staffed` | Three Houston hospitals, December 2025 to January 2026 | 50 / 143 / 494 |
| `academic_va_2026_staffed` | A research collaboration across three Virginia universities, spring 2026 | 14 / 34 / 231 |
| `dmv` | A motor-vehicle agency (institutional workflow tests) | |

## Running

```
git submodule update --init
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
export OPENAI_API_KEY=dummy OPENAI_BASE_URL=http://127.0.0.1:8000/v1   # any value works in rule mode
PYTHONPATH=vendor/tinytroupe:. .venv/bin/python -m pytest tests/

# one rule-mode run
PYTHONPATH=vendor/tinytroupe:. .venv/bin/python -m simulator.generate \
    simulator/scenario/scenarios/gulfstar_2026_staffed.yaml --seed 1000 --out runs/g1000 --no-index \
    --calibration enron_v6 --archetypes sampled --behavior v11
```

Each run writes per-person maildirs, `messages.jsonl`, the answer key, `stats.json`, and a manifest with the code
commit, configuration, and seeds. Language-model mode adds `--writer llm --reader llm --llm-url ... --llm-model ...`.

## Data

Enron and Apache mailing lists are public corpora and are not redistributed here; `calibration/parse_enron.py` and
`calibration/fetch_apache.py` build them. Canonicalization groups duplicate copies and quoted descendants and
reconstructs threads, and the corpus is split by actor, thread, and duplicate family into `D_G-train` (fitting),
`D_G-dev` (sealed: measured, never fitted), `D_A-train` (auditors), and `D_final` (opened once). Real messages calibrate
behavior and never enter a simulated world as facts.

## Results behind the paper

| Paper result | Files |
|---|---|
| Engine freeze: test suite and byte-for-byte reproduction | `results/exp13/pytest_engine-v11.log`, `results/exp13/repro_engine-v11.txt` |
| Five-population triangulation (Fig. 2, criterion table) | `results/exp13/tri_v11_staffed_all.json`, `results/exp13/tri_v10_staffed_all.json`, `results/triangulation_rule_v{9,10}_g26_fixed.json`, `results/exp13/fig5.py`, `results/exp13/tri5.py` |
| Diagnosis of the model without processes | `results/exp10/diag_convergence.json`, `results/exp10/tri_relabel.json`, `results/exp11/` |
| Conversation cascades | `results/exp12/cascades_r1.json`, `results/exp12/exp12_cascades.py` |
| Rota, handoffs, and coverage (hospital run) | `results/exp13/rota_gulfstar_s1000.json`, `results/exp13/rota_report.py` |
| Language-model smoke test | `results/exp13/smoke_check.json`, `results/exp13/smoke_check.py` |
| Phase 1 writer-backend matrix and cost | `results/phase1/ledger.json`, `results/phase1/prices.json`, `results/phase1/collect.py` |
| Epistemic correctness, 500 worlds | `results/e1_population.json` |
| Counterfactual ground truth | `results/counterfactual.json` |
| Decision models | `results/decision_models*.json` |
| Writer grid and copy audit | `results/writer_grid_*`, `results/copy_audit*.json` |

Every result file has a `.manifest.json` with the code commit, command, and seeds that produced it.

## License and third-party code

TinyTroupe (Microsoft, MIT) is vendored as a pinned submodule; `SimPerson` subclasses `TinyPerson`. OrgForge
(MIT) is a design reference and is not executed.
