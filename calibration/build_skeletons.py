"""Controlled-realization skeletons from D_G-dev (writer-grid stage 1).

Each skeleton is the *what* of one real development-split message -- archetype,
channel, speech act, urgency, reply status, abstract fact slots -- with the
real deidentified realization kept alongside as the matched reference. Every
writer backend realizes the identical skeleton set, so backends differ only in
the *how*, and the generated set can be scored against exactly the real
messages it was conditioned on (D_G-dev, the generator-selection split; never
D_A-train or D_final).

Same construction path as calibration/build_lora_data.py (deidentify, speech
act, urgency, status, archetype from the role files), stratified per
archetype so rare archetypes are represented.

Run: python -m calibration.build_skeletons [per_archetype]
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from calibration.build_lora_data import load_split_ids
from calibration.deidentify import deidentify, infer_speech_act, infer_status, infer_urgency

SPLIT = "G-dev"


def sample(corpus: str, messages_path: Path, roles_path: Path, ids: set[str], per_arch: int, rng: random.Random):
    roles = json.loads(roles_path.read_text())
    reservoir: dict[str, list[dict]] = {}
    seen: dict[str, int] = {}
    with messages_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["message_id"] not in ids:
                continue
            role = roles.get(d["sender"])
            body = d["body"] or ""
            if role is None or len(body.split()) < 5:
                continue
            arch = role["archetype_id"]
            real, slots = deidentify(body)
            sk = {
                "corpus": corpus,
                "message_id": d["message_id"],
                "archetype": arch,
                "channel": "email",
                "act": infer_speech_act(body),
                "urgency": infer_urgency(body),
                "status": infer_status(d["subject"]),
                "allowed_fact_slots": slots,
                "reference": real[:2000],
            }
            n = seen.get(arch, 0)
            seen[arch] = n + 1
            bucket = reservoir.setdefault(arch, [])
            if len(bucket) < per_arch:
                bucket.append(sk)
            else:
                j = rng.randint(0, n)
                if j < per_arch:
                    bucket[j] = sk
    return reservoir


def main(per_arch: int = 60) -> None:
    rng = random.Random(0)
    manifest = Path("calibration/processed/partition_manifest.jsonl")
    out = Path("calibration/skeletons/dev_skeletons.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for corpus in ("enron", "apache"):
        ids = load_split_ids(manifest, corpus, SPLIT)
        res = sample(corpus, Path(f"calibration/processed/{corpus}_messages.jsonl"),
                     Path(f"calibration/processed/{corpus}_roles.json"), ids, per_arch, rng)
        for arch in sorted(res):
            rows.extend(res[arch])
        print(f"{corpus}: {len(ids)} {SPLIT} ids, {sum(len(v) for v in res.values())} skeletons over {len(res)} archetypes")
    for i, r in enumerate(rows):
        r["skeleton_id"] = f"sk{i:05d}"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {out}: {len(rows)} skeletons")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
