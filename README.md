# Epistemic Society

Epistemic Society simulates the email of an institution, such as a company, a hospital system or a research
collaboration. Each run produces the mail together with an answer key of who knew what, when, and how they learned
it. No simulated email asserts something its sender could not have known.

Paper: *Epistemic Society: Who Knew What, When?* — arXiv link to be added (`arXiv:XXXX.XXXXX`).

The released engine is the tag `engine-v11`, which the paper calls v1.0.

## The simulator

### Epistemic model

Code: [`simulator/epistemics/`](simulator/epistemics/) and [`simulator/engine/`](simulator/engine/).

The world holds versioned facts. Knowledge moves by email or by an unobserved channel:
- a meeting;
- a shift handoff;
- a shared workspace;
- news;
- word of mouth.

Every transfer creates an acquisition record for the receiving person, with its source and artifact. Beliefs cite
evidence.

Every claim in a proposed email is checked against the sender's own evidence before the email is written. A person
can relay something false they were told, but cannot assert a true fact they never learned.

### Reading

Code: [`simulator/society/`](simulator/society/) and [`simulator/slots/`](simulator/slots/).

Email is plain text. A recipient scans the inbox, opens some messages and reads them. Only the claims the reader
recovers from the text enter their evidence.

### Society

Every person has a role and a communication style. A world names its k tracked people. A cast template adds n
untracked people at high fidelity and m at low fidelity.

### Institutions as processes

Code: [`simulator/institutions/`](simulator/institutions/).

Organizations are staffed from occupational shares. Process types are configured per institution type: hospital,
university or energy trading. They cover:
- meeting series;
- attendance obligations, regrets, cancellations and delegation;
- minutes and action items;
- duties that set availability;
- shift rotas with handoffs and coverage requests.

Each configured value names its source in [`docs/evidence/processes.yaml`](docs/evidence/processes.yaml).

### Behavioral calibration

Code: [`calibration/`](calibration/). Profiles: [`calibration/profiles/`](calibration/profiles/).

When people are active, whom they write to, whether and how fast they reply, and how threads continue are fitted on
the Enron corpus and Apache mailing lists. Language models only write and read the mail.

## Generating a world

A world starts from a brief: a short JSON description of the organizations, people and events. Examples are in
[`simulator/scenario/briefs/`](simulator/scenario/briefs/). The builder turns a brief into a staffed world file:

```
python -m simulator.scenario.builders.multi_world my_brief.json --out my_world.yaml
```

## Worlds

Three worlds come with the repository, in [`simulator/scenario/scenarios/`](simulator/scenario/scenarios/). Their
people, organizations and events are invented.

| World | Setting | Period | k / n / m |
|---|---|---|---|
| [Meridian](simulator/scenario/scenarios/meridian_2001_staffed.yaml) | A Houston energy-trading firm | August 2001, 30 days | 50 / 135 / 585 |
| [Gulfstar](simulator/scenario/scenarios/gulfstar_2026_staffed.yaml) | Three Houston hospitals | December 2025 to January 2026, 40 days | 50 / 143 / 494 |
| [Academia](simulator/scenario/scenarios/academic_va_2026_staffed.yaml) | A research collaboration across three Virginia universities | February to March 2026, 35 days | 14 / 34 / 231 |

## Running

```
git clone --recurse-submodules https://github.com/soumyaxyz/Epistemic-Society.git && cd Epistemic-Society
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
export PYTHONPATH=vendor/tinytroupe:. OPENAI_API_KEY=dummy OPENAI_BASE_URL=http://127.0.0.1:8000/v1

.venv/bin/python -m simulator.generate simulator/scenario/scenarios/gulfstar_2026_staffed.yaml \
    --seed 1000 --out runs/gulfstar --calibration enron_v6 --archetypes sampled --behavior v11
```

A run writes each person's mailbox as `.eml` files and the answer key to `runs/gulfstar/`.

To write and read the mail with a language model, add:

```
--writer llm --reader llm --llm-url URL --llm-model NAME --sendtime-audit
```

`URL` is any OpenAI-compatible endpoint. Without these options the `OPENAI_*` values are never used.

## Data

Enron and the Apache mailing lists are public and are not redistributed here.
[`calibration/parse_enron.py`](calibration/parse_enron.py) and
[`calibration/fetch_apache.py`](calibration/fetch_apache.py) build them.

## Acknowledgments

Epistemic Society builds on [TinyTroupe](https://github.com/microsoft/TinyTroupe) (Microsoft), included as a pinned
submodule in [`vendor/`](vendor/).

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE) for details.
