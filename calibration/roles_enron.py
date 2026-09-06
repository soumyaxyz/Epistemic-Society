"""Phase 5.2+5.3 for Enron: unsupervised role clustering plus the
stylometric/network features that feed persona synthesis (PLAN.md Phase 5,
docs/persona_distillation_plan.md's "Pipeline" steps 2-3).

Consolidated into one script under time pressure (2026-09-06): both steps
stream the same D_G-train messages per sender, so one pass does both rather
than reading ~380k messages twice. Reduced scope, documented rather than
hidden: no ISI/FERC-Aspen position data exists (docs/dataset_audit.md,
verified 2026-08-16), so clustering is unsupervised-only on behavioral
features -- KMeans(k=5) over volume/recipient-breadth/reply-rate/greeting-
formality, not fit against any labeled ground truth. Cluster labels are
data-driven descriptions of the dominant distinguishing feature, not job
titles -- inferring "executive" from behavior alone is exactly the kind of
content-based role inference docs/persona_distillation_plan.md's contradiction
resolution ruled out.

Reads only D_G-train (per docs/dataset_audit.md's leakage contract) --
this is generator-construction, must never touch D_G-dev/A-train/final.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

_GREETING = re.compile(r"^\s*(hi|hello|dear|hey|good morning|good afternoon)\b", re.IGNORECASE)
_SIGNOFF = re.compile(r"\b(regards|thanks|thank you|best|sincerely|cheers)\b", re.IGNORECASE)
_QUESTION = re.compile(r"\?")


@dataclass
class SenderStats:
    message_count: int = 0
    recipient_counts: list = field(default_factory=list)
    word_counts: list = field(default_factory=list)
    greetings: int = 0
    signoffs: int = 0
    questions: int = 0
    distinct_recipients: set = field(default_factory=set)
    thread_ids: set = field(default_factory=set)
    replies: int = 0  # subject starts with "Re:" as a reply-rate proxy


def load_g_train_ids(manifest_path: Path, corpus: str) -> set[str]:
    ids = set()
    with manifest_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["source_corpus"] == corpus and d["split"] == "G-train":
                ids.add(d["message_id"])
    return ids


def collect_stats(messages_path: Path, g_train_ids: set[str]) -> dict[str, SenderStats]:
    stats: dict[str, SenderStats] = defaultdict(SenderStats)
    with messages_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["message_id"] not in g_train_ids:
                continue
            s = stats[d["sender"]]
            s.message_count += 1
            s.recipient_counts.append(len(d["recipients"]))
            s.distinct_recipients.update(d["recipients"])
            s.thread_ids.add(d["thread_id"])
            body = d["body"] or ""
            words = body.split()
            s.word_counts.append(len(words))
            first_lines = "\n".join(body.splitlines()[:3])
            if _GREETING.search(first_lines):
                s.greetings += 1
            if _SIGNOFF.search(body[-200:]):
                s.signoffs += 1
            s.questions += len(_QUESTION.findall(body))
            if d["subject"].strip().lower().startswith("re:"):
                s.replies += 1
    return stats


def feature_vector(s: SenderStats) -> list[float]:
    n = max(s.message_count, 1)
    return [
        np.log1p(s.message_count),
        float(np.mean(s.recipient_counts)) if s.recipient_counts else 0.0,
        len(s.distinct_recipients) / n,
        s.replies / n,
        float(np.mean(s.word_counts)) if s.word_counts else 0.0,
        s.greetings / n,
        s.signoffs / n,
        s.questions / n,
    ]


FEATURE_NAMES = [
    "log_message_count",
    "avg_recipients",
    "recipient_breadth_ratio",
    "reply_rate",
    "avg_words_per_message",
    "greeting_rate",
    "signoff_rate",
    "questions_per_message",
]


def label_cluster(centroid: np.ndarray, feature_names: list[str]) -> str:
    """Data-driven label: the feature this centroid is most extreme on,
    relative to the other centroids, described directly rather than named
    after an inferred job title."""
    idx = int(np.argmax(np.abs(centroid)))
    direction = "high" if centroid[idx] > 0 else "low"
    return f"{direction}-{feature_names[idx]}"


def main() -> None:
    g_train_ids = load_g_train_ids(Path("calibration/processed/partition_manifest.jsonl"), "enron")
    print(f"D_G-train Enron messages: {len(g_train_ids)}")

    stats = collect_stats(Path("calibration/processed/enron_messages.jsonl"), g_train_ids)
    senders = [s for s in stats if stats[s].message_count >= 5]  # need enough signal to cluster
    print(f"senders with >=5 G-train messages: {len(senders)}")

    X = np.array([feature_vector(stats[s]) for s in senders])
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)

    k = 5
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    labels = km.labels_
    cluster_names = [label_cluster(km.cluster_centers_[i], FEATURE_NAMES) for i in range(k)]

    out = {}
    for sender, cluster_idx in zip(senders, labels):
        out[sender] = {
            "archetype_id": f"enron_{cluster_names[cluster_idx]}_{cluster_idx}",
            "message_count": stats[sender].message_count,
        }

    out_path = Path("calibration/processed/enron_roles.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path}, {len(out)} senders across {k} clusters")
    for i in range(k):
        members = [s for s, c in zip(senders, labels) if c == i]
        print(f"  cluster {i} ({cluster_names[i]}): {len(members)} senders")


if __name__ == "__main__":
    main()
