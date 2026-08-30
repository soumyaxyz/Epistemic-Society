"""Run dependency-group resolution against real, parsed corpus jsonl files
(PLAN.md Phase 5.7's prerequisite) and report the grouping statistics --
first real run, 2026-08-29, against parse_enron.py's/parse_apache.py's
output rather than the small inline fixtures test_dependency_groups.py uses.

Writes the message_id -> group_id assignment as jsonl, which 5.7's own next
step (drawing the actual train/dev/final split) consumes so a thread/quote/
duplicate family never straddles a partition boundary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from calibration.dependency_groups import resolve_dependency_groups
from calibration.schema import Message


def load_messages(paths: list[Path]) -> list[Message]:
    messages: list[Message] = []
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                d["recipients"] = tuple(d["recipients"])
                messages.append(Message(**d))
    return messages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="inputs", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=Path("calibration/processed/dependency_groups.jsonl")
    )
    args = parser.parse_args()

    messages = load_messages(args.inputs)
    print(f"loaded {len(messages)} messages from {len(args.inputs)} file(s)", file=sys.stderr)

    assignment, report = resolve_dependency_groups(messages)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for message_id, group_id in assignment.items():
            f.write(json.dumps({"message_id": message_id, "group_id": group_id}) + "\n")

    print(f"assignment written -> {args.out}", file=sys.stderr)
    print(
        json.dumps(
            {
                "total_messages": report.total_messages,
                "total_groups": report.total_groups,
                "thread_id_links": report.thread_id_links,
                "quote_links": report.quote_links,
                "duplicate_links": report.duplicate_links,
                "largest_group_size": report.largest_group_size,
                "largest_group_share": round(report.largest_group_share, 6),
                "suppressed_boilerplate_lines": report.suppressed_boilerplate_lines,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
