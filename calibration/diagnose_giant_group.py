"""One-off diagnostic (not part of the pipeline): re-run dependency-group
resolution with instrumentation to find out WHAT specifically bridges
separate clusters together into the 55,523-message giant group found
2026-08-29 running run_dependency_groups.py against the real Enron corpus.

Reimplements the same three-signal union-find as dependency_groups.py but
logs every merge where both sides are already non-trivial in size (a
"bridge" merge -- the kind that turns many small legitimate clusters into
one giant component), together with the piece of text or thread-id that
caused it. Throwaway diagnostic; not imported by anything, not tested.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from calibration.dependency_groups import (
    MAX_DISTINCT_OWN_SENDERS,
    MAX_POSTING_LIST,
    MIN_QUOTE_OVERLAP,
    _body_fingerprint,
    _distinctive,
    _hash_line,
    _is_automated_sender,
    split_own_and_quoted,
)
from calibration.schema import Message

BRIDGE_THRESHOLD = 25  # both components at least this big -> log it


class SizedUnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n
        self.size = [1] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return None
        sa, sb = self.size[ra], self.size[rb]
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] = sa + sb
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return (sa, sb)


def load_messages(paths: list[Path]) -> list[Message]:
    messages = []
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                d["recipients"] = tuple(d["recipients"])
                messages.append(Message(**d))
    return messages


def main() -> None:
    import sys

    paths = [Path(p) for p in sys.argv[1:]] or [Path("calibration/processed/enron_messages.jsonl")]
    messages = load_messages(paths)
    n = len(messages)
    uf = SizedUnionFind(n)
    bridges = []

    # Signal 1: thread_id
    by_thread: dict[str, int] = {}
    for i, m in enumerate(messages):
        anchor = by_thread.setdefault(m.thread_id, i)
        if anchor != i:
            result = uf.union(anchor, i)
            if result and min(result) >= BRIDGE_THRESHOLD:
                bridges.append(("thread_id", result, m.thread_id, m.subject))

    # Pass A: own-line index + duplicate fingerprints (Signal 3, now
    # included -- missing from this diagnostic's first Enron-only run),
    # suppression counted across own+quoted occurrences plus distinct-own-
    # sender count, and automated senders excluded from anchoring (matches
    # the 2026-08-29 fixes).
    own_line_index: dict[bytes, list[int]] = defaultdict(list)
    line_message_count: dict[bytes, int] = defaultdict(int)
    line_own_senders: dict[bytes, set[str]] = defaultdict(set)
    by_fingerprint: dict[bytes, int] = {}
    for i, m in enumerate(messages):
        own, quoted = split_own_and_quoted(m.body)
        seen_this_message: set[bytes] = set()
        automated = _is_automated_sender(m.sender)
        for line in _distinctive(own):
            h = _hash_line(line)
            seen_this_message.add(h)
            if not automated:
                own_line_index[h].append(i)
                line_own_senders[h].add(m.sender)
        for line in _distinctive(quoted):
            seen_this_message.add(_hash_line(line))
        for h in seen_this_message:
            line_message_count[h] += 1

        if not automated:
            fingerprint = _body_fingerprint(m.sender, m.timestamp, m.recipients, own)
            if fingerprint:
                anchor = by_fingerprint.setdefault(fingerprint, i)
                if anchor != i:
                    result = uf.union(anchor, i)
                    if result and min(result) >= BRIDGE_THRESHOLD:
                        bridges.append(("duplicate", result, f"sender={m.sender}", None))

    suppressed = {h for h, cnt in line_message_count.items() if cnt > MAX_POSTING_LIST}
    suppressed |= {
        h for h, senders in line_own_senders.items() if len(senders) > MAX_DISTINCT_OWN_SENDERS
    }
    for h in suppressed:
        own_line_index.pop(h, None)

    # Pass B: quote links, aggregated per candidate original and gated on
    # MIN_QUOTE_OVERLAP (matches the 2026-08-30 fix).
    line_text_by_hash: dict[bytes, str] = {}
    for i, m in enumerate(messages):
        own, quoted = split_own_and_quoted(m.body)
        for line in _distinctive(own):
            h = _hash_line(line)
            if h not in line_text_by_hash:
                line_text_by_hash[h] = line
        distinctive_quoted = _distinctive(quoted)
        if not distinctive_quoted:
            continue
        matches_by_candidate: dict[int, list[bytes]] = defaultdict(list)
        for line in distinctive_quoted:
            h = _hash_line(line)
            for j in own_line_index.get(h, ()):
                if j != i and messages[j].timestamp <= m.timestamp:
                    matches_by_candidate[j].append(h)
        total = len(distinctive_quoted)
        for j, hashes in matches_by_candidate.items():
            if len(hashes) / total < MIN_QUOTE_OVERLAP:
                continue
            result = uf.union(i, j)
            if result and min(result) >= BRIDGE_THRESHOLD:
                sample = line_text_by_hash.get(hashes[0], "?")
                bridges.append(("quote", result, sample, None))

    bridges.sort(key=lambda b: min(b[1]), reverse=True)

    print(f"total bridge merges (both sides >= {BRIDGE_THRESHOLD}): {len(bridges)}")
    print()
    print("=== top 25 bridge merges by smaller-side size ===")
    for kind, (sa, sb), key, extra in bridges[:25]:
        key_repr = repr(key)[:120]
        print(f"[{kind}] sizes=({sa},{sb}) key={key_repr}")

    # Final giant component members, for a sample look.
    roots: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        roots[uf.find(i)].append(i)
    giant_root = max(roots, key=lambda r: len(roots[r]))
    giant = roots[giant_root]
    print()
    print(f"giant component size: {len(giant)}")
    corpora = defaultdict(int)
    for i in giant:
        corpora[messages[i].source_corpus] += 1
    print(f"source_corpus breakdown of giant component: {dict(corpora)}")
    senders = defaultdict(int)
    thread_ids = defaultdict(int)
    for i in giant:
        senders[messages[i].sender] += 1
        thread_ids[messages[i].thread_id] += 1
    print(f"distinct senders in giant component: {len(senders)}")
    print(f"distinct thread_ids in giant component: {len(thread_ids)}")
    print("top 10 senders in giant component:")
    for s, c in sorted(senders.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {c:6d}  {s}")
    print("top 10 thread_ids (subjects) in giant component:")
    subj_by_tid = {}
    for i in giant:
        subj_by_tid.setdefault(messages[i].thread_id, messages[i].subject)
    for tid, c in sorted(thread_ids.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {c:6d}  {tid}  subject={subj_by_tid.get(tid, '')!r}")


if __name__ == "__main__":
    main()
