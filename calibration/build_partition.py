"""Draw the actual D_G-train / D_G-dev / D_A-train / D_final partition
(PLAN.md Phase 5.7, docs/dataset_audit.md "Mandatory partition and use
contract"). First real run, 2026-09-06.

Interpretation of the contract, made concrete (documented here since the
contract itself leaves the exact mapping under-specified and a design
decision has to be made to actually draw a split):

- D_G-train / D_G-dev fit the generator (structural policies, archetypes,
  RAG index, LoRA data) -- drawn from BOTH corpora, since eq. (9) has Apache
  supply its own technical-list register alongside Enron's mailbox-oriented
  policy. Each corpus is split independently; Apache is split by project
  first, then time, per docs/dataset_audit.md; Enron is split by time alone
  (chronological purge) since it has no natural project axis.
- D_A-train is a THIRD, chronologically later slice the generator never
  fits on, reserved to train the adversarial source oracle -- not "the
  other corpus" (both corpora already jointly feed the generator above).
- D_final is the last, most recent slice, sealed until the one-shot test.

Every split boundary is drawn at dependency-group granularity (never
mid-group) using each group's earliest message timestamp, so no thread/
quote/duplicate family straddles a boundary -- the entire reason PLAN.md
5.7's prerequisite (dependency-group resolution) had to be right before this
script could be trusted.

Apache project extracted from the recipient mailing-list address (e.g.
"tomcat-dev@jakarta.apache.org" -> "tomcat-dev"), since parse_apache.py's
Message schema doesn't carry a project field of its own.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

# Proportions by group count, not message count -- deliberate: a single
# giant group shouldn't be allowed to skew which time slice a boundary
# falls in, and PLAN.md's 2026-08-30 fix already drove group sizes down to
# a near-uniform regime (largest indivisible family < 0.25% of either
# corpus) where this distinction barely matters in practice.
TRAIN, DEV, ORACLE, FINAL = 0.55, 0.15, 0.15, 0.15

_LIST_RE = re.compile(r"^([a-zA-Z0-9_.+-]+)@")


def apache_project(recipients: list[str]) -> str:
    for r in recipients:
        if r.endswith(".apache.org"):
            m = _LIST_RE.match(r)
            if m:
                return m.group(1)
    return "unknown"


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def split_groups_by_time(group_times: list[tuple[str, str]]) -> dict[str, str]:
    """group_times: [(group_id, earliest_timestamp), ...]. Returns
    group_id -> split name, cut purely by count in chronological order."""
    ordered = sorted(group_times, key=lambda gt: gt[1])
    n = len(ordered)
    i_train = int(n * TRAIN)
    i_dev = i_train + int(n * DEV)
    i_oracle = i_dev + int(n * ORACLE)
    assignment = {}
    for idx, (gid, _) in enumerate(ordered):
        if idx < i_train:
            assignment[gid] = "G-train"
        elif idx < i_dev:
            assignment[gid] = "G-dev"
        elif idx < i_oracle:
            assignment[gid] = "A-train"
        else:
            assignment[gid] = "final"
    return assignment


def main() -> None:
    print("loading dependency groups...")
    msg_to_group: dict[str, str] = {}
    for row in load_jsonl(Path("calibration/processed/dependency_groups.jsonl")):
        msg_to_group[row["message_id"]] = row["group_id"]

    print("loading messages...")
    enron_msgs = list(load_jsonl(Path("calibration/processed/enron_messages.jsonl")))
    apache_msgs = list(load_jsonl(Path("calibration/processed/apache_messages.jsonl")))

    # --- Enron: chronological purge only, by dependency-group earliest time.
    group_earliest: dict[str, str] = {}
    for m in enron_msgs:
        gid = msg_to_group[m["message_id"]]
        t = m["timestamp"]
        if gid not in group_earliest or t < group_earliest[gid]:
            group_earliest[gid] = t
    enron_group_split = split_groups_by_time(list(group_earliest.items()))

    # --- Apache: project-then-time. Split each project's own groups
    # independently by the same proportions, then union.
    project_of: dict[str, str] = {}
    for m in apache_msgs:
        gid = msg_to_group[m["message_id"]]
        if gid not in project_of:
            project_of[gid] = apache_project(m["recipients"])

    group_earliest_by_project: dict[str, dict[str, str]] = defaultdict(dict)
    for m in apache_msgs:
        gid = msg_to_group[m["message_id"]]
        t = m["timestamp"]
        proj = project_of[gid]
        d = group_earliest_by_project[proj]
        if gid not in d or t < d[gid]:
            d[gid] = t

    apache_group_split: dict[str, str] = {}
    for proj, times in group_earliest_by_project.items():
        apache_group_split.update(split_groups_by_time(list(times.items())))

    # --- Emit the manifest: message_id -> split, plus corpus/group for audit.
    out_path = Path("calibration/processed/partition_manifest.jsonl")
    counts: dict[tuple[str, str], int] = defaultdict(int)
    with out_path.open("w", encoding="utf-8") as f:
        for m in enron_msgs:
            gid = msg_to_group[m["message_id"]]
            split = enron_group_split[gid]
            counts[("enron", split)] += 1
            f.write(
                json.dumps(
                    {"message_id": m["message_id"], "source_corpus": "enron", "split": split}
                )
                + "\n"
            )
        for m in apache_msgs:
            gid = msg_to_group[m["message_id"]]
            split = apache_group_split[gid]
            counts[("apache", split)] += 1
            f.write(
                json.dumps(
                    {"message_id": m["message_id"], "source_corpus": "apache", "split": split}
                )
                + "\n"
            )

    print(f"manifest written -> {out_path}")
    print(json.dumps({f"{c}/{s}": n for (c, s), n in sorted(counts.items())}, indent=2))


if __name__ == "__main__":
    main()
