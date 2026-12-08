# Epistemic Society

Epistemic Society simulates the email of an institution, such as a company, a hospital system or a research
collaboration. Each run produces the mail together with an answer key of who knew what, when, and how they learned
it. No simulated email asserts something its sender could not have known.

Paper: *Epistemic Society: Who Knew What, When?* — arXiv link to be added (`arXiv:XXXX.XXXXX`).

v1.0 is the release that ships with the paper. The engine on `dev` is 1.0.0-dev, behavior bundle v14.

## The simulator

### World and organizations

Code: [`simulator/engine/`](simulator/engine/).

A thin global GameMaster keeps the world state W(t): time, calendars, shared conditions and dated external events.
Public events come from recorded sources or from the scenario; an event the scenario does not define did not happen.
Organization-local GameMasters issue scoped events as peers of the global one. Neither decides what a person does.

People observe world conditions that reach them: local weather in their own city, market series on their work feed.
Each person has goals, commitments, relationships and their own evidence, and decides when to write, to whom and why.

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
can relay something false they were told, but cannot assert a true fact they never learned. A channel check
(ChannelOK) also gates every act: email needs an address book or directory entry, a call needs the phone book, word of
mouth needs a personal tie.

### Writing and reading

Code: [`simulator/society/`](simulator/society/) and [`simulator/slots/`](simulator/slots/).

The engine decides the act, the recipients, the time and the authorized claims. The writer only puts them into words,
in the sender's voice: their occupation, organization, seniority and personal style archetype. Manner lines for each
person are written once per scenario by one fixed model and stored with the scenario, so every writer backend writes
for the same people.

Email is plain text. A recipient scans the inbox, opens some messages and reads them. Only the claims the reader
recovers from the text enter their evidence.

### Society

Every person has a role and a communication style. A world names its k tracked people. A cast template adds n
untracked people at high fidelity and m at low fidelity.

### Mail states

Delivered mail is every message, the ground truth of the answer key. Stored mail is the mailboxes of the k tracked
people at the end of the run, the output. People file, archive and leave mail unread; they delete it only for a
motive, such as removing evidence. The scenario declares the motive; it becomes active when the person learns a given
fact, and every deletion is logged in the answer key.

### Institutions as processes

Code: [`simulator/institutions/`](simulator/institutions/).

Organizations are staffed from occupational shares. Process types are configured per institution type: hospital,
university or energy trading. They cover:
- meeting series, minutes and action items;
- work queues, deadlines, document circulation and approval chains;
- escalation, delegation and reporting;
- duties that set availability;
- shift rotas with handoffs and coverage requests.

Work produces the mail. A task takes the owner's time, displaces discretionary mail and can stall. A request is
delivered, read, acknowledged by a reply and resolved by the work product.

Each configured value names its source in [`docs/evidence/processes.yaml`](docs/evidence/processes.yaml).

### Behavioral evidence

Code: [`calibration/`](calibration/). Profiles: [`calibration/profiles/`](calibration/profiles/).

Behavior comes from mechanisms: when people check and send mail, whom they write to, whether and how fast they reply,
and how threads continue. Each parameter records its source and evidence class in [`docs/evidence/`](docs/evidence/).
Independent studies come first; Enron-derived estimates serve only as a labeled fallback where no study covers the
quantity; values without either are marked as assumptions. Enron and the Apache mailing lists are the two real
datasets the worlds are compared with. Language models only write and read the mail.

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
| [Meridian](simulator/scenario/scenarios/meridian_2001_staffed.yaml) | A Houston energy-trading firm | August 2001, 30 days | 50 / 97 / 547 |
| [Gulfstar](simulator/scenario/scenarios/gulfstar_2026_staffed.yaml) | Three Houston hospitals | December 2025 to January 2026, 40 days | 50 / 143 / 494 |
| [Academia](simulator/scenario/scenarios/academic_va_2026_staffed.yaml) | A research collaboration across three Virginia universities | February to March 2026, 35 days | 14 / 34 / 231 |

## Running

```
git clone --recurse-submodules https://github.com/soumyaxyz/Epistemic-Society.git && cd Epistemic-Society
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
export PYTHONPATH=vendor/tinytroupe:. OPENAI_API_KEY=dummy OPENAI_BASE_URL=http://127.0.0.1:8000/v1

.venv/bin/python -m simulator.generate simulator/scenario/scenarios/gulfstar_2026_staffed.yaml \
    --seed 1000 --out runs/gulfstar --calibration enron_v10 --archetypes off --behavior v14
```

A run writes each tracked person's mailbox as `.eml` files and the answer key to `runs/gulfstar/`.

To write and read the mail with a language model, add:

```
--writer llm --reader llm --llm-url URL --llm-model NAME --sendtime-audit --manner-file MANNERS.json
```

`MANNERS.json` holds the scenario's manner lines, written once by
[`simulator/slots/manner_cache.py`](simulator/slots/manner_cache.py) and stored with the scenario in
`simulator/scenario/manners/`.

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
