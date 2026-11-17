# Epistemic Society

Epistemic Society simulates the email of an institution, such as a company, a hospital system or a research
collaboration. Each run produces two things:
- the mail itself;
- an answer key recording who knew what, when, and how they learned it.

No simulated email asserts something its sender could not have known.

Paper: *Epistemic Society: Who Knew What, When?* — arXiv link to be added (`arXiv:XXXX.XXXXX`).

The released engine is the tag `engine-v11`, which the paper calls v1.0.

## Install

Tested with Python 3.14.

```
git clone --recurse-submodules https://github.com/soumyaxyz/Epistemic-Society.git
cd Epistemic-Society
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
export PYTHONPATH=vendor/tinytroupe:. OPENAI_API_KEY=dummy OPENAI_BASE_URL=http://127.0.0.1:8000/v1
```

The two `OPENAI_*` variables must be set, but any value works unless you use a language-model writer or reader.

## Quick start

A one-week motor-vehicle office, which takes a few seconds:

```
.venv/bin/python -m simulator.generate simulator/scenario/scenarios/dmv.yaml --seed 0 --out runs/dmv
```

A hospital world with fitted behavior, here limited to 3 days (about 10 seconds):

```
.venv/bin/python -m simulator.generate simulator/scenario/scenarios/gulfstar_2026_staffed.yaml \
    --seed 1000 --out runs/gulfstar --days 3 --calibration enron_v6 --archetypes sampled --behavior v11
```

Each run prints a summary line: emails sent, reply rate, and the unsupported-assertion rate (`uar`). The `uar` is
always 0.

## Worlds

The worlds are in `simulator/scenario/scenarios/`:

| File | World | Start | Days |
|---|---|---|---|
| `meridian_2001_staffed.yaml` | Meridian, a fictional Houston energy-trading firm | 2001-08-06 | 30 |
| `gulfstar_2026_staffed.yaml` | Gulfstar, three fictional Houston hospitals | 2025-12-08 | 40 |
| `academic_va_2026_staffed.yaml` | A research collaboration across three fictional Virginia universities | 2026-02-02 | 35 |
| `dmv.yaml` | A small motor-vehicle office | 2025-03-03 | 7 |

The worlds without `_staffed` are the same three worlds without occupational staffing.

People, organizations and events in every world are invented. To build a new world:
1. Write a brief like those in `simulator/scenario/briefs/`.
2. Generate the world with `python -m simulator.scenario.builders.multi_world <brief>.json`.

## Output

```
runs/gulfstar/
  mailboxes/<person>/inbox/*.eml, sent/*.eml, messages.jsonl
  answer_key/            messages, acquisitions (knowledge.jsonl), reads, meetings, provenance, world facts, audit
  stats.json             run summary
  manifest.json          code commit, command and seed
  scenario.frozen.yaml   the exact scenario that ran
```

Rule mode, the default, is reproducible from the scenario and the seed.

## Language-model writer and reader

Any OpenAI-compatible endpoint works, for example vLLM:

```
.venv/bin/python -m simulator.generate <scenario> --seed 0 --out runs/llm \
    --writer llm --reader llm --llm-url http://127.0.0.1:8000/v1 --llm-model <model> --sendtime-audit
```

`--sendtime-audit` checks every generated email against what its sender knows. If the email still fails after
regeneration, it is replaced with a template. `python -m simulator.generate --help` lists all options.

## Tests

```
.venv/bin/python -m pytest tests/
```

## Paper results

The result files behind the paper are in `results/`, and the figure scripts are in `paper/`. Every result file has
a `.manifest.json` with the commit, command and seeds that produced it.

## Data

The fitted behavior profiles are in `calibration/profiles/`. They were fitted on the Enron corpus and Apache mailing
lists. Those corpora are public and are not redistributed here. Rebuild them with `calibration/parse_enron.py` and
`calibration/fetch_apache.py`.

## Third-party code

TinyTroupe (Microsoft, MIT license) is included as a pinned submodule in `vendor/`.
