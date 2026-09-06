"""Phase 5.4: persona card synthesis (PLAN.md Phase 5,
docs/persona_distillation_plan.md's "Pipeline" step 4).

Scope, per the plan's "What a persona archetype actually contains" section:
style facets (formality/verbosity/directness/jargon/greeting-signoff/
question-use) and interaction-pattern facets (initiate-vs-respond ratio,
recipient breadth, reciprocity) ONLY. No goals, no expertise, no identity --
those are scenario-assigned per the resolved contradiction in that doc.

Re-streams each corpus once (rather than caching per-sender feature vectors
out of roles_enron.py/roles_apache.py) to aggregate directly per archetype
rather than per sender -- simpler under time pressure than plumbing feature
vectors through a second file format, at the cost of a second pass over
D_G-train. Still only D_G-train, same leakage boundary as role resolution.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

_GREETING = re.compile(r"^\s*(hi|hello|dear|hey|good morning|good afternoon)\b", re.IGNORECASE)
_SIGNOFF = re.compile(r"\b(regards|thanks|thank you|best|sincerely|cheers)\b", re.IGNORECASE)
_QUESTION = re.compile(r"\?")
_JARGON_HINT = re.compile(
    r"\b(re:|fwd:|attached|per|regarding|pursuant|thereof|herein|api|config|patch|ticket)\b",
    re.IGNORECASE,
)


def load_g_train_ids(manifest_path: Path, corpus: str) -> set[str]:
    ids = set()
    with manifest_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["source_corpus"] == corpus and d["split"] == "G-train":
                ids.add(d["message_id"])
    return ids


def synthesize(corpus: str, messages_path: Path, roles_path: Path, g_train_ids: set[str]) -> None:
    roles = json.loads(roles_path.read_text())
    agg: dict[str, dict] = defaultdict(
        lambda: dict(
            n_messages=0,
            n_senders=set(),
            word_counts=[],
            greetings=0,
            signoffs=0,
            questions=0,
            jargon_hits=0,
            replies=0,
            initiations=0,
            recipient_counts=[],
        )
    )

    with messages_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["message_id"] not in g_train_ids:
                continue
            role = roles.get(d["sender"])
            if role is None:
                continue
            arch = role["archetype_id"]
            a = agg[arch]
            body = d["body"] or ""
            a["n_messages"] += 1
            a["n_senders"].add(d["sender"])
            a["word_counts"].append(len(body.split()))
            first_lines = "\n".join(body.splitlines()[:3])
            if _GREETING.search(first_lines):
                a["greetings"] += 1
            if _SIGNOFF.search(body[-200:]):
                a["signoffs"] += 1
            a["questions"] += len(_QUESTION.findall(body))
            a["jargon_hits"] += len(_JARGON_HINT.findall(body))
            a["recipient_counts"].append(len(d["recipients"]))
            if d["subject"].strip().lower().startswith("re:"):
                a["replies"] += 1
            else:
                a["initiations"] += 1

    out_dir = Path("calibration/personas")
    out_dir.mkdir(parents=True, exist_ok=True)
    for arch, a in agg.items():
        n = max(a["n_messages"], 1)
        words = np.array(a["word_counts"]) if a["word_counts"] else np.array([0])
        card = {
            "archetype_id": arch,
            "source_corpus": corpus,
            "n_senders": len(a["n_senders"]),
            "n_messages_g_train": a["n_messages"],
            "style": {
                "avg_words_per_message": float(words.mean()),
                "median_words_per_message": float(np.median(words)),
                "greeting_rate": a["greetings"] / n,
                "signoff_rate": a["signoffs"] / n,
                "questions_per_message": a["questions"] / n,
                "jargon_hits_per_message": a["jargon_hits"] / n,
            },
            "interaction_pattern": {
                "initiation_rate": a["initiations"] / n,
                "reply_rate": a["replies"] / n,
                "avg_recipients": float(np.mean(a["recipient_counts"])) if a["recipient_counts"] else 0.0,
            },
        }
        out_path = out_dir / f"{arch}.json"
        out_path.write_text(json.dumps(card, indent=2))
        print(f"wrote {out_path}: {a['n_messages']} msgs, {len(a['n_senders'])} senders")


def main() -> None:
    manifest = Path("calibration/processed/partition_manifest.jsonl")
    synthesize(
        "enron",
        Path("calibration/processed/enron_messages.jsonl"),
        Path("calibration/processed/enron_roles.json"),
        load_g_train_ids(manifest, "enron"),
    )
    synthesize(
        "apache",
        Path("calibration/processed/apache_messages.jsonl"),
        Path("calibration/processed/apache_roles.json"),
        load_g_train_ids(manifest, "apache"),
    )


if __name__ == "__main__":
    main()
