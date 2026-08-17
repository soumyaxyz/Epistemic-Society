"""Dependency-group resolution (PLAN.md Phase 5.7's prerequisite,
docs/dataset_audit.md "Mandatory partition and use contract").

The contract requires that no thread, duplicate/quote family, or
communication neighbourhood straddle a holdout boundary. Apache satisfies
this from headers alone -- its References/In-Reply-To chains already produce
a real thread root, which parse_apache.py encodes as thread_id. Enron does
not: the export that produced the corpus dropped both headers (verified --
zero matches corpus-wide), and its subject-heuristic thread_id is too weak
to trust for a leakage boundary, since 157 of a 500-message sample had no
subject at all.

So grouping here is evidence-combining rather than header-following, over
three signals merged by union-find:

  1. thread_id agreement (real chains for Apache, a weak prior for Enron)
  2. quoted-text matching -- a message that quotes a distinctive line
     belongs with the earlier message that wrote that line originally
  3. near-duplicate bodies from the same sender, catching the same physical
     message re-exported into several custodians' folders under different
     Message-IDs (Message-ID dedup in the parsers already removes the easy case)

Signal 2 is what makes this defensible for Enron. It deliberately errs
toward over-grouping: merging two families that are actually unrelated costs
effective corpus size, while missing a real link leaks quoted content across
the boundary and silently invalidates the sealed test. Given that asymmetry,
over-grouping is the correct failure mode -- but only up to a point, which is
what MAX_POSTING_LIST below guards.

Enron quoting is not '>'-prefixed. Lotus Notes emitted "-----Original
Message-----" and "---- Forwarded by ----" separators with the original text
following unprefixed, so both conventions are handled.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from calibration.schema import Message

# A quoted line is only usable as evidence if it is distinctive enough that
# two unrelated messages are unlikely to share it. Short lines ("thanks",
# "-----", a lone signature) are exactly the false-link risk.
MIN_DISTINCTIVE_LEN = 40

# Cap indexed lines per message so the index stays bounded on the full
# ~500k-message Enron corpus. Longest lines are the most distinctive.
MAX_INDEXED_LINES = 12

# A line originally written by more than this many distinct messages is not
# authorship evidence -- it is a corporate disclaimer, a mailing-list footer,
# or a template. Linking on it would merge thousands of unrelated families
# into one blob and destroy the partition rather than protect it. Such lines
# are dropped from the index entirely.
MAX_POSTING_LIST = 50

_QUOTE_SEPARATORS = re.compile(
    r"^\s*(?:"
    r"-+\s*Original Message\s*-+"
    r"|-+\s*Forwarded by\b.*"
    r"|-+\s*Inline attachment follows\s*-+"
    r"|On .{0,120}\bwrote:\s*"
    r"|At \d{1,2}:\d{2} (?:AM|PM) .{0,80}, .{0,80} wrote:\s*"
    r")\s*$",
    re.IGNORECASE,
)

_QUOTE_PREFIX = re.compile(r"^\s*>+\s?")

# Lines that carry no authorship signal and would over-link if indexed.
_BOILERPLATE = re.compile(
    r"^\s*(?:"
    r"[-=_*#~]{4,}"
    r"|(?:from|to|cc|bcc|sent|date|subject|reply-to)\s*:"
    r"|https?://\S+$"
    r")",
    re.IGNORECASE,
)


class _UnionFind:
    def __init__(self, size: int) -> None:
        self._parent = list(range(size))
        self._rank = [0] * size

    def find(self, x: int) -> int:
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[x] != root:  # path compression
            self._parent[x], x = root, self._parent[x]
        return root

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1
        return True


def _normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", _QUOTE_PREFIX.sub("", line)).strip().lower()


def _hash_line(line: str) -> bytes:
    return hashlib.blake2b(line.encode("utf-8"), digest_size=8).digest()


def split_own_and_quoted(body: str) -> tuple[list[str], list[str]]:
    """Partition a body into the sender's own lines and the material it is
    quoting. Everything after the first Notes/Outlook-style separator is
    quoted; '>'-prefixed lines are quoted wherever they appear."""
    own: list[str] = []
    quoted: list[str] = []
    past_separator = False

    for raw in body.splitlines():
        if not past_separator and _QUOTE_SEPARATORS.match(raw):
            past_separator = True
            continue
        if past_separator or raw.lstrip().startswith(">"):
            quoted.append(raw)
        else:
            own.append(raw)

    return own, quoted


def _distinctive(lines: Iterable[str]) -> list[str]:
    """Normalized, de-duplicated, boilerplate-stripped lines long enough to
    identify a specific piece of writing, longest first and capped."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in lines:
        norm = _normalize_line(raw)
        if len(norm) < MIN_DISTINCTIVE_LEN or _BOILERPLATE.match(norm):
            continue
        if norm in seen:
            continue
        seen.add(norm)
        out.append(norm)
    out.sort(key=len, reverse=True)
    return out[:MAX_INDEXED_LINES]


def _body_fingerprint(sender: str, own_lines: Sequence[str]) -> bytes:
    normalized = " ".join(_normalize_line(line) for line in own_lines).strip()
    if len(normalized) < MIN_DISTINCTIVE_LEN:
        return b""  # too short to distinguish; never fingerprint-link on it
    return hashlib.blake2b(
        (sender + "\x00" + normalized).encode("utf-8"), digest_size=16
    ).digest()


@dataclass(frozen=True)
class GroupingReport:
    """What each signal actually contributed -- reported rather than assumed,
    because "quoted-text matching is carrying the Enron split" is a claim that
    needs a number behind it before the partition is trusted."""

    total_messages: int
    total_groups: int
    thread_id_links: int
    quote_links: int
    duplicate_links: int
    largest_group_size: int
    suppressed_boilerplate_lines: int

    @property
    def largest_group_share(self) -> float:
        """A single group swallowing a large share of the corpus means
        over-grouping has gone wrong -- worth failing a partition over."""
        return self.largest_group_size / self.total_messages if self.total_messages else 0.0


def resolve_dependency_groups(
    messages: Sequence[Message],
) -> tuple[dict[str, str], GroupingReport]:
    """Map every message_id to a dependency-group id.

    The group id is the message_id of the group's earliest message by
    (timestamp, message_id) -- deterministic, and meaningful as the family's
    root rather than an opaque counter."""
    n = len(messages)
    uf = _UnionFind(n)
    counts = {"thread_id": 0, "quote": 0, "duplicate": 0}

    # Signal 1: shared thread_id.
    by_thread: dict[str, int] = {}
    for i, m in enumerate(messages):
        anchor = by_thread.setdefault(m.thread_id, i)
        if anchor != i and uf.union(anchor, i):
            counts["thread_id"] += 1

    # Pass A: split each body once, indexing own lines and fingerprints.
    own_line_index: dict[bytes, list[int]] = defaultdict(list)
    by_fingerprint: dict[bytes, int] = {}
    for i, m in enumerate(messages):
        own, _ = split_own_and_quoted(m.body)
        for line in _distinctive(own):
            own_line_index[_hash_line(line)].append(i)

        # Signal 3: near-duplicate body from the same sender.
        fingerprint = _body_fingerprint(m.sender, own)
        if fingerprint:
            anchor = by_fingerprint.setdefault(fingerprint, i)
            if anchor != i and uf.union(anchor, i):
                counts["duplicate"] += 1

    # Drop template/disclaimer lines before they can merge unrelated families.
    suppressed = [h for h, posts in own_line_index.items() if len(posts) > MAX_POSTING_LIST]
    for h in suppressed:
        del own_line_index[h]

    # Pass B: Signal 2 -- link each message backward to whoever originally
    # wrote the text it is quoting.
    for i, m in enumerate(messages):
        _, quoted = split_own_and_quoted(m.body)
        if not quoted:
            continue
        for line in _distinctive(quoted):
            for j in own_line_index.get(_hash_line(line), ()):
                if j == i:
                    continue
                # The quoted original must predate the quoting message.
                if messages[j].timestamp <= m.timestamp and uf.union(i, j):
                    counts["quote"] += 1

    # Resolve roots -> a stable, meaningful group id.
    members: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        members[uf.find(i)].append(i)

    assignment: dict[str, str] = {}
    largest = 0
    for group in members.values():
        root_idx = min(group, key=lambda i: (messages[i].timestamp, messages[i].message_id))
        group_id = messages[root_idx].message_id
        largest = max(largest, len(group))
        for i in group:
            assignment[messages[i].message_id] = group_id

    report = GroupingReport(
        total_messages=n,
        total_groups=len(members),
        thread_id_links=counts["thread_id"],
        quote_links=counts["quote"],
        duplicate_links=counts["duplicate"],
        largest_group_size=largest,
        suppressed_boilerplate_lines=len(suppressed),
    )
    return assignment, report
