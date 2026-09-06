"""Phase 5.5: behavioral RAG index (PLAN.md Phase 5,
docs/persona_distillation_plan.md's "Behavioral RAG" section).

Schema per entry, per spec: (archetype, channel, initiation/reply status,
speech act, relationship type, urgency, abstract fact slots, deidentified
realization). "relationship type" is reported "unspecified" throughout --
no org chart or social-graph-derived relationship typing exists in this
pipeline, and inferring one from message content would cross the same
line docs/persona_distillation_plan.md's contradiction resolution draws
around expertise/goals. speech_act/urgency are cheap heuristics
(deidentify.py), not a real classifier.

Scope reduction, documented: caps at MAX_PER_ARCHETYPE real messages per
archetype (sampled, not exhaustive) rather than embedding the full
D_G-train -- millions of embeddings is not a one-day-budget operation, and
this fully demonstrates the retrieval mechanism E3/E4's ablation needs
(no-retrieval / correct-archetype / random-same-archetype / mismatched-
archetype / irrelevant-retrieval controls) without pretending to be
production-scale coverage.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from calibration.deidentify import deidentify, infer_speech_act, infer_status, infer_urgency

MAX_PER_ARCHETYPE = 300


def load_g_train_ids(manifest_path: Path, corpus: str) -> set[str]:
    ids = set()
    with manifest_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["source_corpus"] == corpus and d["split"] == "G-train":
                ids.add(d["message_id"])
    return ids


def sample_entries(corpus: str, messages_path: Path, roles_path: Path, g_train_ids: set[str], rng: random.Random):
    roles = json.loads(roles_path.read_text())
    reservoir: dict[str, list[dict]] = {}
    seen: dict[str, int] = {}

    with messages_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["message_id"] not in g_train_ids:
                continue
            role = roles.get(d["sender"])
            if role is None:
                continue
            arch = role["archetype_id"]
            body = d["body"] or ""
            if len(body.split()) < 5:
                continue  # too short to be a useful demonstration
            realization, slots = deidentify(body)
            entry = {
                "archetype": arch,
                "channel": "email",
                "status": infer_status(d["subject"]),
                "speech_act": infer_speech_act(body),
                "relationship_type": "unspecified",
                "urgency": infer_urgency(body),
                "abstract_fact_slots": slots,
                "deidentified_realization": realization[:2000],
            }
            n = seen.get(arch, 0)
            seen[arch] = n + 1
            bucket = reservoir.setdefault(arch, [])
            if len(bucket) < MAX_PER_ARCHETYPE:
                bucket.append(entry)
            else:
                j = rng.randint(0, n)
                if j < MAX_PER_ARCHETYPE:
                    bucket[j] = entry
    return reservoir


def main() -> None:
    rng = random.Random(0)
    manifest = Path("calibration/processed/partition_manifest.jsonl")

    all_entries: list[dict] = []
    for corpus, messages_path, roles_path in [
        ("enron", Path("calibration/processed/enron_messages.jsonl"), Path("calibration/processed/enron_roles.json")),
        ("apache", Path("calibration/processed/apache_messages.jsonl"), Path("calibration/processed/apache_roles.json")),
    ]:
        g_train_ids = load_g_train_ids(manifest, corpus)
        reservoir = sample_entries(corpus, messages_path, roles_path, g_train_ids, rng)
        for arch, bucket in reservoir.items():
            all_entries.extend(bucket)
        print(f"{corpus}: sampled {sum(len(v) for v in reservoir.values())} entries across {len(reservoir)} archetypes")

    print(f"total RAG entries: {len(all_entries)}; embedding with all-MiniLM-L6-v2...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    texts = [e["deidentified_realization"] for e in all_entries]
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True)

    out_dir = Path("calibration/rag_index")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "entries.jsonl").open("w", encoding="utf-8") as f:
        for e in all_entries:
            f.write(json.dumps(e) + "\n")
    np.save(out_dir / "embeddings.npy", embeddings)
    print(f"wrote {out_dir}/entries.jsonl ({len(all_entries)} entries) and embeddings.npy {embeddings.shape}")


if __name__ == "__main__":
    main()
