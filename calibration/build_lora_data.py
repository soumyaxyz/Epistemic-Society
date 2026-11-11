"""Phase 5.6: LoRA training-data construction (PLAN.md Phase 5,
docs/persona_distillation_plan.md's "LoRA" section).

Pairs: (archetype, channel, relationship, act, urgency, allowed_fact_slots)
-> normalized_realization, same typed-placeholder contract as the RAG index
(calibration/deidentify.py, shared). "relationship" reported "unspecified"
for the same reason as build_rag_index.py.

Scope reduction, documented: MAX_PER_ARCHETYPE sampled pairs, same
time-budget rationale as the RAG index -- this is enough real data to run
an actual LoRA fine-tune (HPC, ops/hpc/), not a claim of
production-scale training-set coverage. No exact-copy/rare-sequence/
membership audit is run here; persona_distillation_plan.md requires one
before any adapter trained on this data leaves the controlled environment
-- out of scope for today's pass, flagged rather than skipped silently.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from calibration.deidentify import deidentify, infer_speech_act, infer_status, infer_urgency
from simulator.evaluation.textutil import strip_quoted

MAX_PER_ARCHETYPE = 500


def load_split_ids(manifest_path: Path, corpus: str, split: str) -> set[str]:
    ids = set()
    with manifest_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["source_corpus"] == corpus and d["split"] == split:
                ids.add(d["message_id"])
    return ids


def sample_pairs(messages_path: Path, roles_path: Path, ids: set[str], rng: random.Random):
    roles = json.loads(roles_path.read_text())
    reservoir: dict[str, list[dict]] = {}
    seen: dict[str, int] = {}

    with messages_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["message_id"] not in ids:
                continue
            role = roles.get(d["sender"])
            if role is None:
                continue
            arch = role["archetype_id"]
            # the writer writes only the sender's own text; the simulator appends the quoted history itself
            body = strip_quoted(d["body"] or "")
            if len(body.split()) < 5:
                continue
            realization, slots = deidentify(body)
            status = infer_status(d["subject"])
            if status in ("new", "initiation") and (d.get("subject") or "").strip():
                # the writer writes the subject of a new email itself (D1: real email; LLMWriter asks for a
                # 'Subject:' line), so new-mail targets carry the real, de-identified subject line
                subj, sslots = deidentify(d["subject"].strip())
                realization = f"Subject: {subj}\n\n{realization}"
                slots = sorted(set(slots) | set(sslots))
            pair = {
                "message_id": d["message_id"],
                "archetype": arch,
                "channel": "email",
                "relationship": "unspecified",
                "act": infer_speech_act(body),
                "urgency": infer_urgency(body),
                "status": status,
                "allowed_fact_slots": slots,
                "normalized_realization": realization[:2000],
            }
            n = seen.get(arch, 0)
            seen[arch] = n + 1
            bucket = reservoir.setdefault(arch, [])
            if len(bucket) < MAX_PER_ARCHETYPE:
                bucket.append(pair)
            else:
                j = rng.randint(0, n)
                if j < MAX_PER_ARCHETYPE:
                    bucket[j] = pair
    return reservoir


def main() -> None:
    rng = random.Random(0)
    manifest = Path("calibration/processed/partition_manifest.jsonl")
    out_dir = Path("calibration/lora_data")
    out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as out_f:
        for corpus, messages_path, roles_path in [
            ("enron", Path("calibration/processed/enron_messages.jsonl"), Path("calibration/processed/enron_roles.json")),
            ("apache", Path("calibration/processed/apache_messages.jsonl"), Path("calibration/processed/apache_roles.json")),
        ]:
            ids = load_split_ids(manifest, corpus, "G-train")
            reservoir = sample_pairs(messages_path, roles_path, ids, rng)
            for arch, bucket in reservoir.items():
                for pair in bucket:
                    out_f.write(json.dumps(pair) + "\n")
                    total += 1
            print(f"{corpus}: {sum(len(v) for v in reservoir.values())} pairs across {len(reservoir)} archetypes")

    print(f"wrote {out_dir}/train.jsonl: {total} total pairs")


if __name__ == "__main__":
    main()
