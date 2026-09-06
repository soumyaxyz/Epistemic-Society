"""E3/E4 controlled-realization generation (PLAN.md Phase 6, manuscript
Table 2/5.2's "Controlled realization replays identical sender, time,
recipient, channel, intent, and authorized-claim skeletons").

Scope reduction, documented (2026-09-06, one-day budget): a fixed set of
fully-authorized claim/intent skeletons stand in for a live Auth_Lambda-
gated run -- this tests the REALIZATION layer (backend + conditioning ->
surface text) in isolation, holding the "what" fixed and varying only the
"how", which is exactly what controlled realization is defined to isolate.
It is not a claim that the full epistemic engine was exercised end to end
for this generation; that integration (SimPerson archetype-conditioned
rendering wired to a live Auth_Lambda-authorized skeleton) remains a
real gap, noted in PLAN.md rather than silently skipped.

Conditions implemented: L-base (generic prompt), L-arch (archetype style
card in the prompt), L-rag (archetype + retrieved same-archetype exemplars).
L-lora/L-combined/L-full require a trained adapter -- reported as run or
not-run honestly by the caller depending on whether one exists by the time
this is invoked.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

from openai import OpenAI

# Fixed authorized-claim skeletons: (intent, claim_text, recipient_role).
# Deliberately generic/business-email in register so the same skeleton is
# plausible for both Enron- and Apache-style archetypes.
SKELETONS = [
    ("status_update", "the deliverable is on track for the deadline", "a colleague"),
    ("question", "whether the review is scheduled for this week", "a colleague"),
    ("scheduling", "requesting a meeting time to discuss the open issue", "a colleague"),
    ("fyi", "sharing a relevant update the recipient should be aware of", "a colleague"),
    ("follow_up", "checking on the status of a previous request", "a colleague"),
]


def load_archetypes() -> dict[str, dict]:
    cards = {}
    for path in Path("calibration/personas").glob("*.json"):
        card = json.loads(path.read_text())
        cards[card["archetype_id"]] = card
    return cards


def load_rag_entries() -> tuple[list[dict], dict]:
    path = Path("calibration/rag_index/entries.jsonl")
    if not path.exists():
        return [], {}
    entries = [json.loads(line) for line in path.open()]
    by_archetype: dict[str, list[dict]] = {}
    for e in entries:
        by_archetype.setdefault(e["archetype"], []).append(e)
    return entries, by_archetype


def style_summary(card: dict) -> str:
    st = card["style"]
    ip = card["interaction_pattern"]
    return (
        f"Typical message length: {st['avg_words_per_message']:.0f} words. "
        f"Greets the recipient {st['greeting_rate']*100:.0f}% of the time, "
        f"signs off formally {st['signoff_rate']*100:.0f}% of the time. "
        f"Asks {st['questions_per_message']:.2f} questions per message on average. "
        f"Initiates (rather than replies to) {ip['initiation_rate']*100:.0f}% of the time, "
        f"typically addressing {ip['avg_recipients']:.1f} recipients."
    )


def build_prompt(condition: str, intent: str, claim: str, archetype_card: dict | None, exemplars: list[str]) -> str:
    base = (
        f"Write a short, realistic workplace email. The purpose of the email ({intent}) is: {claim}. "
        "Write only the email body, no subject line, no explanation."
    )
    if condition == "L-base" or archetype_card is None:
        return base
    style = style_summary(archetype_card)
    prompt = f"{base}\n\nMatch this writer's typical style: {style}"
    if condition == "L-rag" and exemplars:
        examples = "\n---\n".join(exemplars[:2])
        prompt += f"\n\nHere are examples of this writer's real (deidentified) past emails for reference:\n{examples}"
    return prompt


# Conditions whose backend is the LoRA adapter (ops/hpc/train_lora.sbatch,
# served via serve_vllm_lora.sbatch's "archetype" model name) rather than the
# base model -- L-combined reuses L-rag's archetype+exemplar prompt, since
# "combined" per Table 2 is archetype + RAG + LoRA together, with LoRA being
# the backend swap and RAG/archetype the prompt-side conditioning.
_LORA_CONDITIONS = {"L-lora": "L-arch", "L-combined": "L-rag"}


def generate(
    conditions: list[str],
    n_per_condition: int,
    out_path: Path,
    base_url: str,
    model: str = "pkg-sim",
    lora_base_url: str | None = None,
    lora_model: str = "archetype",
    seed: int = 0,
) -> None:
    client = OpenAI(base_url=base_url, api_key="dummy")
    lora_client = OpenAI(base_url=lora_base_url or base_url, api_key="dummy") if lora_base_url else None
    archetypes = load_archetypes()
    _, rag_by_archetype = load_rag_entries()
    rng = random.Random(seed)
    arch_ids = list(archetypes.keys())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for condition in conditions:
            prompt_condition = _LORA_CONDITIONS.get(condition, condition)
            use_client = lora_client if condition in _LORA_CONDITIONS and lora_client else client
            use_model = lora_model if condition in _LORA_CONDITIONS and lora_client else model
            for i in range(n_per_condition):
                intent, claim, _ = rng.choice(SKELETONS)
                arch_id = rng.choice(arch_ids) if prompt_condition != "L-base" else None
                card = archetypes.get(arch_id) if arch_id else None
                exemplars = (
                    [e["deidentified_realization"] for e in rag_by_archetype.get(arch_id, [])]
                    if prompt_condition == "L-rag"
                    else []
                )
                prompt = build_prompt(prompt_condition, intent, claim, card, exemplars)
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
                            "archetype": arch_id,
                            "intent": intent,
                            "claim": claim,
                            "text": text,
                        }
                    )
                    + "\n"
                )
                print(f"[{condition}] {i+1}/{n_per_condition} done")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", default=["L-base", "L-arch", "L-rag"])
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("calibration/generated/controlled_realization.jsonl"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--lora-base-url", default=os.environ.get("OPENAI_LORA_BASE_URL"))
    args = parser.parse_args()
    generate(args.conditions, args.n, args.out, args.base_url, lora_base_url=args.lora_base_url)
