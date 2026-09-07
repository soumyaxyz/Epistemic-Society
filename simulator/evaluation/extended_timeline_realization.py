"""Live extended-timeline multi-agent generation for Table 4's group-window
scale (PLAN.md Phase 6 E3/E4). Closes the one gap `calibration/packetize.py`
left explicitly unfilled: "a single condition currently produces at most
~39 messages total across ALL archetypes combined with no multi-party
structure among them" -- this module is the fix for that, not a new
scoring method. `run_packet_oracle`/`run_packet_oracle_text_only`
(simulator/evaluation/source_oracle.py) and `build_synthetic_group_packets`
(calibration/packetize.py) already handle the packet once it exists; the
only thing missing was a real timeline of messages to packetize.

**Requires a reachable LLM backend** (HPC vLLM via SSH tunnel,
matching `controlled_realization.py`'s `--base-url`/`--lora-base-url`
convention: `http://127.0.0.1:8000/v1` base, `:8001/v1` LoRA) -- this
module cannot run in a session with no tunnel open. Everything about the
scenario, roster, and timeline is deterministic and reviewable without a
live backend (see `test_extended_timeline_realization.py`, which exercises
every piece except the actual `client.chat.completions.create` call);
only `generate_group_timelines`'s LLM call itself needs the tunnel.
Before running: the vLLM serving jobs from 2026-09-06 (`serve_vllm.sbatch`
job 32375, `serve_vllm_lora.sbatch` job 32380) have a 4-hour walltime
(`#SBATCH --time=04:00:00`) and will have expired by 2026-09-07 -- both
need `sbatch`-resubmitting on HPC before the tunnel is opened, per
`docs/hpc_infrastructure.md` and this repo's own `ops/hpc/` scripts.

Scope, documented rather than silently assumed away: each message in a
group's timeline is generated independently (no conversation memory
carried between calls -- the backend never sees the group's prior
messages) -- this gives a real multi-party recipient structure and real
elapsed time between messages (both absent from the existing message-level
`controlled_realization.jsonl` set), but not genuine thread continuation
(a reply that actually responds to the prior message's content). That is
sufficient for what `packet_features` actually measures (joint-text
stylometrics + timing + recipient-count topology), which is the real gap
this module exists to close -- not sufficient for a thread-coherence
claim, which nothing here makes.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from openai import OpenAI

from simulator.evaluation.controlled_realization import (
    SKELETONS,
    build_prompt,
    load_archetypes,
    load_rag_entries,
)

_LORA_CONDITIONS = {"L-lora": "L-arch", "L-combined": "L-rag"}

# Generic, clearly-synthetic member identities -- deliberately not styled
# after any real Enron/Apache name, per this repo's anonymization norms
# (docs/persona_catalog.md's disclaimer applies to the same underlying
# archetype cards this module conditions on).
_ROSTER_NAMES = ["Jordan", "Taylor", "Morgan", "Casey", "Riley", "Avery", "Quinn", "Skyler"]

SYNTHETIC_TIMELINE_EPOCH = datetime(2030, 1, 1, 9, 0, 0)


@dataclass(frozen=True)
class GroupMember:
    name: str
    email: str
    archetype_id: str | None


def build_roster(archetype_ids: list[str], size: int, rng: random.Random) -> list[GroupMember]:
    """One archetype per member, sampled with replacement (there are only
    9 archetype cards total, fewer than most useful group sizes)."""
    names = rng.sample(_ROSTER_NAMES, size) if size <= len(_ROSTER_NAMES) else [
        f"Member{i}" for i in range(size)
    ]
    return [
        GroupMember(name=n, email=f"{n.lower()}@synthetic-group.local", archetype_id=rng.choice(archetype_ids) if archetype_ids else None)
        for n in names
    ]


NO_ARCHETYPE_GREETING_RATE = 0.065
"""Fallback greeting probability for L-base (no archetype card, so no
persona-specific style.greeting_rate to calibrate against) -- the overall
real-mailbox greeting rate measured across 492 real D_A-train messages
(simulator/evaluation/source_oracle.py's greeting_rate, PLAN.md 2026-09-07),
not an arbitrary guess."""


def build_group_prompt(
    condition: str,
    intent: str,
    claim: str,
    sender: GroupMember,
    recipient: GroupMember,
    archetype_card: dict | None,
    exemplars: list[str],
    rng: random.Random,
) -> str:
    """Wraps controlled_realization.build_prompt with an explicit named
    recipient -- the existing function never names one (every message-
    level condition addresses a generic "a colleague"), which is fine for
    a single disconnected message but would make a "group" of named
    members meaningless if left as is.

    2026-09-07 fix (item 2's first adversarial-development iteration,
    dev-auditor-validated -- see docs/evaluation_design.md): the ORIGINAL
    version of this function unconditionally instructed "Address the
    email to {name} by name," which forced every synthetic message into a
    named greeting regardless of the sender's own archetype. Real Enron
    mailbox messages greet by name only 6.5% of the time on average, and
    archetype cards already carry their own real greeting_rate (e.g.
    apache_maintainer=0.093, enron_high-greeting_rate_2=0.717) that this
    prompt was silently overriding. Now a per-call coin flip against the
    sender's own archetype greeting_rate (or NO_ARCHETYPE_GREETING_RATE
    for L-base, which has no archetype) decides whether to greet by name
    at all -- calibrating a real, measured stylometric property instead of
    forcing a single behavior on every message."""
    base = build_prompt(condition, intent, claim, archetype_card, exemplars)
    rate = archetype_card["style"]["greeting_rate"] if archetype_card else NO_ARCHETYPE_GREETING_RATE
    if rng.random() < rate:
        return f'{base}\n\nOpen with a brief greeting that addresses {recipient.name} by name (e.g. "Hi {recipient.name},").'
    return (
        f"{base}\n\nDo not open with a greeting or salutation -- start directly with the content, the way a "
        f'quick reply or a busy colleague would. You may still refer to {recipient.name} by name later in the '
        f'body if it reads naturally, but do not begin with "Hi", "Hello", "Dear", or similar.'
    )


def _draw_timestamps(n: int, window_days: float, rng: random.Random) -> list[datetime]:
    """n-1 exponential gaps (mean = window/n-ish) from a fixed synthetic
    epoch, sorted -- gives genuine, nonzero, irregular elapsed time between
    messages, unlike the message-level proxy's all-zero timestamps."""
    if n <= 1:
        return [SYNTHETIC_TIMELINE_EPOCH]
    mean_gap_hours = (window_days * 24.0) / (n - 1)
    t = SYNTHETIC_TIMELINE_EPOCH
    out = [t]
    for _ in range(n - 1):
        gap_hours = rng.expovariate(1.0 / mean_gap_hours)
        t = t + timedelta(hours=gap_hours)
        out.append(t)
    return out


def generate_group_timelines(
    conditions: list[str],
    n_groups_per_condition: int,
    messages_per_group: int,
    out_path: Path,
    base_url: str,
    model: str = "pkg-sim",
    lora_base_url: str | None = None,
    lora_model: str = "archetype",
    roster_size: int = 5,
    window_days: float = 14.0,
    seed: int = 0,
) -> None:
    """The one function in this module that needs a reachable backend.
    Everything upstream of the `.create()` call (roster, prompt, timestamp
    assignment) is deterministic given `seed` and independently testable."""
    client = OpenAI(base_url=base_url, api_key="dummy")
    lora_client = OpenAI(base_url=lora_base_url or base_url, api_key="dummy") if lora_base_url else None
    archetypes = load_archetypes()
    _, rag_by_archetype = load_rag_entries()
    arch_ids = list(archetypes.keys())
    rng = random.Random(seed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for condition in conditions:
            prompt_condition = _LORA_CONDITIONS.get(condition, condition)
            use_client = lora_client if condition in _LORA_CONDITIONS and lora_client else client
            use_model = lora_model if condition in _LORA_CONDITIONS and lora_client else model

            for g in range(n_groups_per_condition):
                group_id = f"{condition}:group{g}"
                roster = build_roster(arch_ids, roster_size, rng)
                timestamps = _draw_timestamps(messages_per_group, window_days, rng)

                for i, ts in enumerate(timestamps):
                    sender = rng.choice(roster)
                    others = [m for m in roster if m is not sender]
                    recipients = rng.sample(others, k=rng.choice([1, 1, 2]))  # mostly 1-to-1, sometimes cc'd
                    intent, claim, _ = rng.choice(SKELETONS)
                    card = archetypes.get(sender.archetype_id) if prompt_condition != "L-base" else None
                    exemplars = (
                        [e["deidentified_realization"] for e in rag_by_archetype.get(sender.archetype_id, [])]
                        if prompt_condition == "L-rag"
                        else []
                    )
                    prompt = build_group_prompt(prompt_condition, intent, claim, sender, recipients[0], card, exemplars, rng)
                    resp = use_client.chat.completions.create(
                        model=use_model,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=300,
                        temperature=0.8,
                    )
                    text = resp.choices[0].message.content
                    f.write(
                        json.dumps(
                            {
                                "condition": condition,
                                "group_id": group_id,
                                "message_id": f"{group_id}:m{i}",
                                "sender": sender.email,
                                "recipients": [r.email for r in recipients],
                                "timestamp": ts.isoformat(),
                                # None for L-base, matching controlled_realization.jsonl's
                                # convention (the roster member still HAS an archetype_id
                                # assigned for L-base -- just unused by the prompt).
                                "archetype": sender.archetype_id if prompt_condition != "L-base" else None,
                                "intent": intent,
                                "claim": claim,
                                "text": text,
                            }
                        )
                        + "\n"
                    )
                    print(f"[{condition}] group {g+1}/{n_groups_per_condition} msg {i+1}/{messages_per_group} done")


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", default=["L-base", "L-arch", "L-rag", "L-lora", "L-combined"])
    parser.add_argument("--n-groups", type=int, default=6)
    parser.add_argument("--messages-per-group", type=int, default=6)
    parser.add_argument("--roster-size", type=int, default=5)
    parser.add_argument("--window-days", type=float, default=14.0)
    parser.add_argument("--out", type=Path, default=Path("calibration/generated/extended_timeline.jsonl"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--lora-base-url", default=os.environ.get("OPENAI_LORA_BASE_URL", "http://127.0.0.1:8001/v1"))
    args = parser.parse_args()
    generate_group_timelines(
        args.conditions,
        args.n_groups,
        args.messages_per_group,
        args.out,
        args.base_url,
        lora_base_url=args.lora_base_url,
        roster_size=args.roster_size,
        window_days=args.window_days,
    )
