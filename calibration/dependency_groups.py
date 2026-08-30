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
  3. near-duplicate physical send events (sender, recipients, timestamp, and
     body all agree) from the same sender, catching the same physical
     message re-exported into several custodians' folders under different
     Message-IDs (Message-ID dedup in the parsers already removes the easy
     case). Body text alone is deliberately not enough -- see
     _body_fingerprint's docstring.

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

# A line genuinely written by one person -- even if quoted back hundreds of
# times -- has exactly one author. A line independently authored (as *own*
# text, not a quote) by more than a handful of distinct senders cannot be
# organic reuse at MIN_DISTINCTIVE_LEN=40 chars; it is a shared template,
# a popular .sig quote, or tool-generated boilerplate. Suppressed regardless
# of total occurrence count, because each individual occurrence can sit well
# under MAX_POSTING_LIST while many such lines still chain a huge component
# together transitively. Real example, Apache corpus, 2026-08-29: literary
# .sig quotes ("long is the way and hard...") and marketing sig blocks each
# independently "written" by hundreds of different senders bridged a
# 254k-message giant component even after the quoted-frequency fix.
MAX_DISTINCT_OWN_SENDERS = 3

# Local-parts of well-known automated/notification senders (case-insensitive).
# Their bodies are templated by construction -- ticket/build-status text
# regenerated near-verbatim across thousands of unrelated tickets/builds --
# so they must never anchor a quote or duplicate link. Real example, Apache
# corpus, 2026-08-29: jira@apache.org (44k messages in the giant component),
# bugzilla@apache.org, and jenkins@*.apache.org dominated it.
_AUTOMATED_LOCAL_PARTS = frozenset(
    {
        "jira",
        "bugzilla",
        "jenkins",
        "buildbot",
        "noreply",
        "no-reply",
        "donotreply",
        "do-not-reply",
        "mailer-daemon",
        "postmaster",
        "notifications",
        "automated",
        "ci",
        "travis",
        "circleci",
    }
)


def _is_automated_sender(sender: str) -> bool:
    return sender.split("@", 1)[0].lower() in _AUTOMATED_LOCAL_PARTS


# Of a quoted block's distinctive lines, at least this fraction must trace
# back to the SAME candidate original before the link is trusted. A real
# quoted reply reproduces most/all of the original verbatim, so a genuine
# match is naturally high-overlap; a boilerplate line riding along inside an
# otherwise-unrelated, mostly-non-matching quote is not. Doesn't (and can't)
# help when the quoted block is entirely boilerplate, with nothing else to
# dilute against -- that failure shape is what MAX_DISTINCT_OWN_SENDERS and
# _is_automated_sender catch instead.
MIN_QUOTE_OVERLAP = 0.5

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
    r"|(?:from|to|cc|bcc|sent|date|subject|reply-to"
    # RFC822 headers, beyond the envelope fields above, that leak into a
    # body when a whole original message (not just its text) gets pasted
    # in as a quote -- e.g. a forwarded "Received:"/"X-Mailer:" chain. Added
    # 2026-08-29: these showed up as real bridge merges (mail-client and
    # routing headers common enough, verbatim, across unrelated messages
    # to chain them together) once the own+quoted posting-list fix stopped
    # masking them behind the disclaimer-boilerplate merges it did catch.
    r"|received|message-id|content-type|content-transfer-encoding"
    r"|mime-version|x-mailer|x-mimeole|x-mimetrack|x-priority"
    r"|x-msmail-priority|x-original-to|return-path|importance"
    r"|content-class"
    r")\s*:"
    r"|https?://\S+$"
    r")",
    re.IGNORECASE,
)

# A stack-trace frame like "at pkg.Class.method(File.java:907)" is fixed
# library code, not authorship evidence -- but the exact line number shifts
# across JDK/dependency versions, so different versions of the SAME frame
# hash to different values and each evades the frequency/distinct-sender
# suppression individually. Blanking the line number collapses them back to
# one hash so those checks can actually see the repeat. Real example, Apache
# corpus, 2026-08-29: "ThreadPoolExecutor.java:907" vs ":830" bridged
# unrelated bug threads by staying individually under both thresholds.
_SOURCE_LOCATION = re.compile(r"(\.\w{1,5}:)\d+(\))")

# A recipient list leaking into a quoted body (Lotus Notes drops the "To:"
# keyword when forwarding, leaving a bare comma-separated address list) is
# addressing metadata, not content -- and a mailing-list/committee address
# list recurs verbatim across many unrelated threads. Detected structurally
# rather than by keyword, since there's no header tag to match on. Real
# example, Enron corpus, 2026-08-29: quoted Notes-style recipient lines like
# "cook/hou/ect@ect, brent hendry/na/enron@enron, tana jones/hou/ect@ect"
# bridged unrelated threads that merely shared a distribution list.
_ADDRESS_TOKEN = re.compile(r"[\w.-]+(?:@|/\w+/\w+@)[\w.-]+")


def _is_address_list(line: str) -> bool:
    tokens = [t.strip() for t in line.split(",")]
    if len(tokens) < 3:
        return False
    return sum(1 for t in tokens if _ADDRESS_TOKEN.search(t)) / len(tokens) >= 0.6


# A line dominated by URL characters (a social/marketing signature block, a
# footnote-style citation) carries no authorship signal even when it isn't
# *purely* a bare URL -- the existing https?://\S+$ boilerplate rule only
# catches a line that IS just a URL. Real example, Apache corpus, 2026-08-29:
# '<https://www.linkedin.com/company/datastax/> <https://github.com/datastax/>'
# and '[1] https://beam.apache.org/contribute/become-a-committer/...' bridged
# unrelated threads despite having non-URL characters around the link(s).
_URL = re.compile(r"https?://\S+")


def _is_link_heavy(line: str) -> bool:
    urls = _URL.findall(line)
    if not urls:
        return False
    return sum(len(u) for u in urls) / len(line) >= 0.6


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
    normalized = re.sub(r"\s+", " ", _QUOTE_PREFIX.sub("", line)).strip().lower()
    return _SOURCE_LOCATION.sub(r"\1#\2", normalized)


def _hash_line(line: str) -> bytes:
    # errors="replace": a malformed header (raw 8-bit bytes in a From:/body
    # line) can leave lone surrogate code points in the decoded string --
    # Python's email parser preserves them via surrogateescape rather than
    # erroring at decode time, but true UTF-8 can't encode a surrogate, so
    # plain .encode("utf-8") raises here. Found on the real Apache corpus,
    # 2026-08-29. Only a hash input; losing exact fidelity for these rare
    # bytes is fine, crashing the whole pipeline over them is not.
    return hashlib.blake2b(line.encode("utf-8", errors="replace"), digest_size=8).digest()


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
        if _is_link_heavy(norm) or _is_address_list(norm):
            continue
        if norm in seen:
            continue
        seen.add(norm)
        out.append(norm)
    out.sort(key=len, reverse=True)
    return out[:MAX_INDEXED_LINES]


def _body_fingerprint(
    sender: str, timestamp: str, recipients: Sequence[str], own_lines: Sequence[str]
) -> bytes:
    """Identity of a physical send event -- same sender, same recipients,
    same timestamp, same body text. A literal re-export of one message into
    several custodians' folders (Message-ID dedup in the parser doesn't
    catch this, since each folder's export assigns its own Message-ID) is
    identical on all four, because it IS the same send event.

    Body text alone used to be the whole fingerprint, which is not enough:
    a prolific sender re-using an identical short cover-note template
    ("Attached please find the agreement for your review...") across many
    genuinely different messages, to different counterparties, at different
    times, shares only the body -- not the send event -- and must not
    fingerprint-link. Real example, 2026-08-30: carol.clair@enron.com
    (in-house counsel) and debra.perlingiere@enron.com's templated
    contract-review emails, and Apache's Maven release managers re-using an
    identical "[VOTE] Release Maven X.Y.Z" template across dozens of
    genuinely different releases, both bridged large chunks of their
    corpora this way even after the quote-linking fixes landed.
    """
    normalized = " ".join(_normalize_line(line) for line in own_lines).strip()
    if len(normalized) < MIN_DISTINCTIVE_LEN:
        return b""  # too short to distinguish; never fingerprint-link on it
    recipient_key = ",".join(sorted(r.lower() for r in recipients))
    identity = "\x00".join((sender, timestamp, recipient_key, normalized))
    # errors="replace": see _hash_line -- a malformed From:/To: header can
    # leave lone surrogates that plain utf-8 encoding can't handle.
    return hashlib.blake2b(identity.encode("utf-8", errors="replace"), digest_size=16).digest()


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

    # Pass A: split each body once, indexing own lines and fingerprints, and
    # a combined own+quoted per-message frequency count used only to detect
    # boilerplate. A line that's rare as original text but constantly
    # re-quoted -- e.g. a legal disclaimer an outbound mail gateway appends,
    # so few messages carry it as their own text but every reply chain that
    # ever touched one of those quotes it back -- must still count toward
    # the posting-list guard. Counting own-side frequency alone (as before
    # 2026-08-29) missed exactly this case and let disclaimers/signatures/
    # ad footers bridge a 55k-message giant component together on the real
    # Enron corpus; see PLAN.md's 2026-08-29 note for the diagnostic.
    own_line_index: dict[bytes, list[int]] = defaultdict(list)
    by_fingerprint: dict[bytes, int] = {}
    line_message_count: dict[bytes, int] = defaultdict(int)
    line_own_senders: dict[bytes, set[str]] = defaultdict(set)
    for i, m in enumerate(messages):
        own, quoted = split_own_and_quoted(m.body)
        seen_this_message: set[bytes] = set()
        # Automated senders' bodies are templated, not authored -- never
        # anchor a quote or duplicate link on their text (see
        # _is_automated_sender). They still count toward the frequency
        # suppression below, and can still quote-match genuine human text.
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

        # Signal 3: near-duplicate body from the same sender.
        if not automated:
            fingerprint = _body_fingerprint(m.sender, m.timestamp, m.recipients, own)
            if fingerprint:
                anchor = by_fingerprint.setdefault(fingerprint, i)
                if anchor != i and uf.union(anchor, i):
                    counts["duplicate"] += 1

    # Drop template/disclaimer/tool-generated lines before they can merge
    # unrelated families -- either quoted+authored too often in total, or
    # independently authored by too many distinct senders (see
    # MAX_DISTINCT_OWN_SENDERS's docstring for why both checks are needed).
    suppressed = {h for h, cnt in line_message_count.items() if cnt > MAX_POSTING_LIST}
    suppressed |= {
        h for h, senders in line_own_senders.items() if len(senders) > MAX_DISTINCT_OWN_SENDERS
    }
    for h in suppressed:
        own_line_index.pop(h, None)

    # Pass B: Signal 2 -- link each message backward to whoever originally
    # wrote the text it is quoting. Evidence is aggregated per candidate
    # original rather than trusting any single matching line: a genuine
    # quoted reply reproduces most/all of the original, so MIN_QUOTE_OVERLAP
    # of THIS message's distinctive quoted lines must trace back to the SAME
    # candidate before the link counts -- one recycled boilerplate line
    # riding along amid otherwise-unrelated quoted content isn't enough.
    for i, m in enumerate(messages):
        _, quoted = split_own_and_quoted(m.body)
        if not quoted:
            continue
        distinctive_quoted = _distinctive(quoted)
        if not distinctive_quoted:
            continue
        matches_by_candidate: dict[int, int] = defaultdict(int)
        for line in distinctive_quoted:
            for j in own_line_index.get(_hash_line(line), ()):
                # The quoted original must predate the quoting message.
                if j != i and messages[j].timestamp <= m.timestamp:
                    matches_by_candidate[j] += 1
        total = len(distinctive_quoted)
        for j, matched in matches_by_candidate.items():
            if matched / total >= MIN_QUOTE_OVERLAP and uf.union(i, j):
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
