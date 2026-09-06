"""Phase 5.2+5.3 for Apache: activity-derived role tiers plus the
stylometric/network features feeding persona synthesis (PLAN.md Phase 5,
docs/persona_distillation_plan.md's "Pipeline" steps 2-3). Consolidated
with roles_enron.py's rationale -- one streaming pass, D_G-train only.

Tiers are activity-quantile-based (maintainer/core-contributor/occasional-
contributor/newcomer), per docs/persona_distillation_plan.md step 2, after
excluding bot/automated senders (docs/dataset_audit.md: git@, bugzilla@,
and dependency_groups.py's broader _AUTOMATED_LOCAL_PARTS list) so a commit-
notification bot never anchors a human archetype.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from calibration.dependency_groups import _is_automated_sender

_GREETING = re.compile(r"^\s*(hi|hello|dear|hey|good morning|good afternoon)\b", re.IGNORECASE)
_SIGNOFF = re.compile(r"\b(regards|thanks|thank you|best|sincerely|cheers)\b", re.IGNORECASE)
_QUESTION = re.compile(r"\?")


def _is_bot(sender: str) -> bool:
    local = sender.split("@", 1)[0].lower()
    return _is_automated_sender(sender) or local == "git" or "bugzilla" in local


@dataclass
class SenderStats:
    message_count: int = 0
    recipient_counts: list = field(default_factory=list)
    word_counts: list = field(default_factory=list)
    greetings: int = 0
    signoffs: int = 0
    questions: int = 0
    thread_ids: set = field(default_factory=set)
    threads_initiated: int = 0  # first message (no Re:) in its thread
    replies: int = 0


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
            if d["message_id"] not in g_train_ids or _is_bot(d["sender"]):
                continue
            s = stats[d["sender"]]
            s.message_count += 1
            s.recipient_counts.append(len(d["recipients"]))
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
            is_reply = d["subject"].strip().lower().startswith("re:")
            if is_reply:
                s.replies += 1
            else:
                s.threads_initiated += 1
    return stats


def assign_tier(message_count: int, thresholds: tuple[float, float, float]) -> str:
    """>p40, not >=p40, for the bottom cut: Apache's activity distribution
    is extremely skewed (2026-09-06, verified: p40 itself is 1 message),
    so >= would put every sender with >=1 message above "newcomer" and
    leave that tier permanently empty."""
    p90, p70, p40 = thresholds
    if message_count >= p90:
        return "maintainer"
    if message_count >= p70:
        return "core-contributor"
    if message_count > p40:
        return "occasional-contributor"
    return "newcomer"


def main() -> None:
    g_train_ids = load_g_train_ids(Path("calibration/processed/partition_manifest.jsonl"), "apache")
    print(f"D_G-train Apache messages: {len(g_train_ids)}")

    stats = collect_stats(Path("calibration/processed/apache_messages.jsonl"), g_train_ids)
    counts = np.array([s.message_count for s in stats.values()])
    p90, p70, p40 = np.percentile(counts, [90, 70, 40])
    print(f"activity percentiles (90/70/40): {p90:.1f} / {p70:.1f} / {p40:.1f}")

    out = {}
    tier_counts: dict[str, int] = defaultdict(int)
    for sender, s in stats.items():
        tier = assign_tier(s.message_count, (p90, p70, p40))
        tier_counts[tier] += 1
        out[sender] = {"archetype_id": f"apache_{tier}", "message_count": s.message_count}

    out_path = Path("calibration/processed/apache_roles.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path}, {len(out)} non-bot senders")
    for tier, n in tier_counts.items():
        print(f"  {tier}: {n} senders")


if __name__ == "__main__":
    main()
