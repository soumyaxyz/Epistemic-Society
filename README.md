# Epistemic Society: Who Knew What, When?

Real communication records are partial observations. An inbox shows what crossed one boundary and hides who held
which evidence, when, and through which path. **Epistemic Society** is a simulator that produces institution-scale
email together with an exact who-knew-what answer key, so that simulated communication can resemble real
communication while staying constrained by what each actor could know.

This repository is the code and the results behind the paper. The released engine is the tag `engine-v11`, which
the paper calls **v1.0**.

## 1. The problem

A stale record, a false report, and a fact that never reached an actor are three different situations, and a real
corpus cannot tell them apart, because nobody recorded who knew what, when. A simulator can record that answer key,
provided it enforces the distinction while the society runs.

## 2. The simulator

**Epistemic model** (`simulator/epistemics/`, `simulator/engine/`). The world holds versioned facts. Every knowledge
transfer, by email or over an unobserved channel (a meeting, a shift handoff, a shared workspace, news, word of
mouth), creates an actor-specific acquisition record with its source and artifact. Beliefs cite evidence. Every claim
in a proposed act is authorized against the sender's own evidence before the act is rendered, so relaying false
testimony is allowed and asserting a true fact one never acquired is blocked. Provenance is a typed acyclic graph.

**Reading** (`simulator/society/`, `simulator/slots/`). Email is plain text. A recipient scans the inbox, opens a
subset, and reads what it opens; the reader sees the email and nothing else, and only the claims it recovers from the
text enter its evidence. Graymail is triaged at the scan stage.

**Society.** Every actor has a role crossed with a communication style. A world names its K tracked people; a cast
template generates N untracked high-fidelity and M low-fidelity agents.

**Institutions as processes** (`simulator/institutions/`). Organizations are staffed from BLS OEWS occupational
shares. Reusable process types, configured per institution type (hospital, university, energy trading), cover
meeting series with obligations (mandatory, expected, optional), regrets, cancellations, delegation to deputies,
minutes and action items. Duties set availability. Nursing and resident rotas run 12-hour shifts, handoffs travel on
an unobserved channel, and each absence triggers a coverage request to the off-shift pool. Every configured value
names its source and evidence level in `docs/evidence/processes.yaml`.

**Behavioral calibration** (`calibration/`). Activation, response, latency, recipients and thread engagement
(continuation and reply-all) are fitted on the training partition of Enron and Apache. The response model is a
logistic regression; language models only write and read. A send-time audit checks every language-model email
against its sender's evidence and falls back to a certified template when regeneration fails.

**Worlds** (`simulator/scenario/scenarios/`).

| World | Setting | K / N / M |
|---|---|---|
| `meridian_2001_staffed` | Houston energy-trading firm, August 2001, specified to resemble Enron | 50 / 135 / 585 |
| `gulfstar_2026_staffed` | Three Houston hospitals, December 2025 to January 2026 | 50 / 143 / 494 |
| `academic_va_2026_staffed` | A research collaboration across three Virginia universities, spring 2026 | 14 / 34 / 231 |

## 3. The tests

| Test | Result | Files |
|---|---|---|
| Epistemic correctness, 500 randomized worlds | Unsupported-assertion rate 0.000 (global-context society 0.508, flat ledger 0.560) at task utility 1.000; 0 of 500 paired hidden worlds leak | `results/e1_population.json` |
| Invariant in a hospital run (Gulfstar, seed 1000) | 1,038 shift-boundary handoffs, 4,423 handoff acts, 12,385 acquisition records, none in the mail corpus; 187 absences each with exactly one outcome; UAR 0 over 18,799 claims | `results/exp13/rota_gulfstar_s1000.json` |
| Language-model run (Academia, 5 days) | 0 emails committed with a failed send-time check; 6,983 acquisition records, none missing a parent; 95.3% of intended claims understood | `results/exp13/smoke_check.json` |
| Writer backends (22, Academia, 35 days, 3 seeds) | Measured GPU-hours, throughput and cost range next to conveyance, fallbacks and writer defects | `results/phase1/ledger.json`, `results/phase1/prices.json` |
| Five-population triangulation | At conversation scale Meridian is 0.18 from Enron A and 0.29 from Enron B, against 0.41 from Gulfstar and 0.32 from Academia (Enron A–B drift 0.27); Gulfstar and Academia separate (0.40 mailbox, 0.18 conversation) | `results/exp13/tri_v11_staffed_all.json` |
| Conversation cascades (Meridian vs Enron) | 10+ message conversations 0.143% vs 0.114%; largest 29 vs 32; 0.3 reply-all storms per run, no caps | `results/exp12/cascades_r1.json` |
| Counterfactual ground truth, 500 paired runs | Causal-descendant F1 0.987 vs 0.198 for a temporal baseline | `results/counterfactual.json` |
| Engine freeze | Test suite 543 passed, 1 skipped; regenerated runs byte-identical to the stored runs | `results/exp13/pytest_engine-v11.log`, `results/exp13/repro_engine-v11.txt` |

The triangulation compares five populations: Enron A (July–September 2001, `D_G-dev`), Enron B (February–April 2001,
`D_G-train`), Meridian, Gulfstar and Academia, with structure energy distances and 95% cluster-bootstrap intervals over
40 test seeds per world. No evaluator trains on Enron. The diagnosis of the model without processes is in
`results/exp10/` and `results/exp11/`.

Every result file has a `.manifest.json` with the code commit, command and seeds that produced it.

## 4. Running

```
git submodule update --init
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
export PYTHONPATH=vendor/tinytroupe:. OPENAI_API_KEY=dummy OPENAI_BASE_URL=http://127.0.0.1:8000/v1
.venv/bin/python -m pytest tests/
```

One rule-mode run of a world:

```
.venv/bin/python -m simulator.generate simulator/scenario/scenarios/gulfstar_2026_staffed.yaml \
    --seed 1000 --out runs/v11/gulfstar_2026/s1000 --no-index \
    --calibration enron_v6 --archetypes sampled --behavior v11
```

Each run writes per-person maildirs, `messages.jsonl`, the answer key, `stats.json` and a manifest. Language-model
mode adds `--writer llm --reader llm --llm-url URL --llm-model NAME` and `--sendtime-audit`.

The triangulation: generate seeds 1000–1039 of the three staffed worlds as above, then

```
.venv/bin/python simulator/evaluation/triangulation.py --out tri.json --workers 4 --threads conv --scale drift \
    --corpus meridian_2001 "runs/v11/meridian_2001/s1*" --corpus gulfstar_2026 "runs/v11/gulfstar_2026/s1*" \
    --corpus academic_va_2026 "runs/v11/academic_va_2026/s1*"
.venv/bin/python results/exp13/tri5.py tri.json
.venv/bin/python results/exp13/fig5.py fig.png v1.0=tri.json
```

## 5. Data

Enron and the Apache mailing lists are public corpora and are not redistributed here. `calibration/parse_enron.py`
and `calibration/fetch_apache.py` build them. Canonicalization groups duplicate copies and quoted descendants and
reconstructs threads, and the corpus is split by actor, thread and duplicate family into `D_G-train` (fitting),
`D_G-dev` (sealed: measured, never fitted), `D_A-train` (auditors) and `D_final` (opened once). Real messages calibrate
behavior and never enter a simulated world as facts.

## Layout

```
simulator/      engine, epistemics, society, institutions, channels, scenarios, slots, tracking, evaluation, benchmark
calibration/    corpus parsing, partitioning, deidentification, model fitting, fitted profiles, LoRA training
tests/          test suite
results/        result files and the scripts that produce them
paper/          figure and table scripts
ops/            scenario-builder inputs for gulfstar_2026
vendor/         TinyTroupe (pinned submodule, MIT)
```

OrgForge (MIT) is a design reference and is not executed.
