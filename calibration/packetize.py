"""Mailbox-window and communication-group-window packet construction for
E3/E4's source oracle (PLAN.md Phase 6, docs/evaluation_design.md: "Audits
run at four packet scales: individual message, complete thread, fixed-
duration tracked-mailbox window, fixed-duration communication-group/ego-
network window. Mailbox and group packets are primary"). Table 4 previously
(2026-09-06) only reached message-level; this closes the mailbox/group gap
on the REAL side as far as possible, and is explicit about where the
SYNTHETIC side is still limited by what the generator has actually
produced so far, rather than fabricating either.

Real side, straightforward data engineering, D_A-train only (never
D_G-train/dev/D_final, per docs/dataset_audit.md's leakage contract):

- mailbox-window packet: one real sender's D_A-train messages, chunked
  into non-overlapping fixed-duration (default 30-day) windows, kept only
  if the window has >= min_messages -- "fixed-duration tracked-mailbox
  window" read literally.
- group-window packet: one dependency_groups.py group (the same
  thread/quote/duplicate-linked family machinery PLAN.md 5.7 already
  hardened against boilerplate-driven false merges), restricted to
  D_A-train and to a bounded size range so neither singleton groups nor
  the residual large real-structure groups (a public petition thread, a
  long JIRA ticket -- both already characterized in PLAN.md as genuine
  structure, not a bug) dominate. This is a real, already-validated
  grouping used as the "communication-group" unit; it is a family of
  messages that reply-to/quote/duplicate each other, not a from-scratch
  sender-co-occurrence ego-network construction built independently here
  -- a scope choice, documented rather than silently substituted for the
  manuscript's exact phrasing.

Synthetic side, honestly constrained by what actually exists: every
synthetic message on disk (calibration/generated/controlled_realization.jsonl)
comes from ONE-SHOT skeleton-based generation calls
(simulator/evaluation/controlled_realization.py) with no elapsed time
between messages and no recipient identity beyond a generic "a colleague"
role -- there is no live continuous-timeline multi-day simulation run to
draw a real synthetic mailbox/group window from (that would require a
reachable LLM backend at a scale beyond what built the existing
30-messages/condition set; HPC access this session does not have,
see PLAN.md's "Manuscript sync queue" section). Rather than fabricate
elapsed time or a social network that doesn't exist, or skip mailbox/group
again entirely:

- mailbox-window proxy (`build_synthetic_mailbox_packets`): group
  synthetic messages by (condition, archetype) -- the one real identity
  axis the generator DOES already attach per message -- and treat each
  group as one synthetic "mailbox" (typically 2-9 messages). Timing
  features are honestly set to 0.0 in simulator/evaluation/source_oracle.py's
  packet_features (no elapsed time exists between skeleton calls), which
  is itself a real, reportable structural tell, not a smoothed-over gap.
- group-window proxy (`build_synthetic_group_packets`, harness added
  2026-09-07): reads `calibration/generated/extended_timeline.jsonl`,
  meant to be produced by `simulator/evaluation/
  extended_timeline_realization.py`'s live multi-agent generation run -- a
  small synthetic roster (named, archetype-conditioned members) exchanging
  messages over a real simulated multi-day window, giving genuine nonzero
  elapsed time and genuine multi-party recipients for the first time on
  the synthetic side. **This is the harness, not yet a completed run** as
  of this note -- it requires a reachable HPC LLM backend
  (SSH tunnel + a resubmitted vLLM serving job; see that module's own
  docstring), not available in the session that wrote it. Returns `[]`
  (not an error) if `extended_timeline.jsonl` doesn't exist yet or has no
  rows for the requested condition, so a caller can tell "not generated
  yet" from "ran and found nothing" without a crash -- check which case
  applies before trusting an empty result.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path


@dataclass(frozen=True)
class Packet:
    """One packet to score as a unit -- a message, mailbox window, or
    group window. `timestamps` entries are None where no real elapsed
    time exists (always true for the synthetic mailbox proxy above)."""

    packet_id: str
    unit: str  # "message" | "mailbox" | "group"
    texts: tuple[str, ...]
    recipients: tuple[tuple[str, ...], ...]
    timestamps: tuple[str | None, ...]

    @property
    def joint_text(self) -> str:
        return "\n\n".join(self.texts)

    @property
    def n_messages(self) -> int:
        return len(self.texts)

    @property
    def n_distinct_recipients(self) -> int:
        seen: set[str] = set()
        for r in self.recipients:
            seen.update(r)
        return len(seen)

    def _sorted_datetimes(self) -> list[datetime]:
        return sorted(datetime.fromisoformat(t) for t in self.timestamps if t)

    @property
    def span_hours(self) -> float:
        dts = self._sorted_datetimes()
        if len(dts) < 2:
            return 0.0
        return (dts[-1] - dts[0]).total_seconds() / 3600.0

    @property
    def mean_gap_hours(self) -> float:
        dts = self._sorted_datetimes()
        if len(dts) < 2:
            return 0.0
        gaps = [(b - a).total_seconds() / 3600.0 for a, b in zip(dts, dts[1:])]
        return sum(gaps) / len(gaps)


def _split_ids(manifest_path: Path, corpus: str, split: str) -> set[str]:
    ids: set[str] = set()
    with manifest_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["source_corpus"] == corpus and d["split"] == split:
                ids.add(d["message_id"])
    return ids


def _messages_in(messages_path: Path, ids: set[str]) -> list[dict]:
    out = []
    with messages_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["message_id"] in ids:
                out.append(d)
    return out


def build_real_mailbox_packets(
    messages_path: Path,
    manifest_path: Path,
    corpus: str,
    *,
    split: str = "A-train",
    window_days: int = 30,
    min_messages: int = 3,
    max_messages_per_window: int = 20,
    n: int = 60,
    seed: int = 0,
) -> list[Packet]:
    """Non-overlapping `window_days`-wide windows per real sender, kept
    only when they contain >= min_messages. Deterministically shuffled and
    capped to `n` so results are reproducible across runs.

    `split` defaults to "A-train" (the locked oracle's own partition, per
    docs/dataset_audit.md) -- pass "G-dev" only from
    simulator/evaluation/adversarial_development.py's dev-iteration path,
    never ad hoc, so the locked-vs-dev distinction stays auditable at the
    call site rather than buried in a parameter."""
    split_ids = _split_ids(manifest_path, corpus, split)
    messages = [m for m in _messages_in(messages_path, split_ids) if m["timestamp"]]

    by_sender: dict[str, list[dict]] = {}
    for m in messages:
        by_sender.setdefault(m["sender"], []).append(m)

    window = timedelta(days=window_days)
    packets: list[Packet] = []
    for sender, msgs in by_sender.items():
        msgs.sort(key=lambda m: m["timestamp"])
        i = 0
        while i < len(msgs):
            start = datetime.fromisoformat(msgs[i]["timestamp"])
            j = i
            while j < len(msgs) and datetime.fromisoformat(msgs[j]["timestamp"]) - start <= window:
                j += 1
            window_msgs = msgs[i:j]
            if len(window_msgs) >= min_messages:
                wm = window_msgs[:max_messages_per_window]
                packets.append(
                    Packet(
                        packet_id=f"mailbox:{corpus}:{sender}:{wm[0]['message_id']}",
                        unit="mailbox",
                        texts=tuple(m["body"] for m in wm),
                        recipients=tuple(tuple(m["recipients"]) for m in wm),
                        timestamps=tuple(m["timestamp"] for m in wm),
                    )
                )
            i = j if j > i else i + 1

    random.Random(seed).shuffle(packets)
    return packets[:n]


def build_real_group_packets(
    messages_path: Path,
    manifest_path: Path,
    dependency_groups_path: Path,
    corpus: str,
    *,
    split: str = "A-train",
    min_size: int = 3,
    max_size: int = 30,
    n: int = 60,
    seed: int = 0,
) -> list[Packet]:
    """One packet per dependency-group (PLAN.md 5.7's thread/quote/
    duplicate-linked family resolver), restricted to a bounded size range.

    `split` defaults to "A-train" -- see build_real_mailbox_packets'
    docstring for why "G-dev" should only ever come from
    simulator/evaluation/adversarial_development.py."""
    split_ids = _split_ids(manifest_path, corpus, split)

    msg_to_group: dict[str, str] = {}
    with dependency_groups_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["message_id"] in split_ids:
                msg_to_group[d["message_id"]] = d["group_id"]

    messages = _messages_in(messages_path, split_ids)
    by_group: dict[str, list[dict]] = {}
    for m in messages:
        gid = msg_to_group.get(m["message_id"])
        if gid is not None:
            by_group.setdefault(gid, []).append(m)

    packets: list[Packet] = []
    for gid, msgs in by_group.items():
        if min_size <= len(msgs) <= max_size:
            ordered = sorted(msgs, key=lambda m: m["timestamp"] or "")
            packets.append(
                Packet(
                    packet_id=f"group:{corpus}:{gid}",
                    unit="group",
                    texts=tuple(m["body"] for m in ordered),
                    recipients=tuple(tuple(m["recipients"]) for m in ordered),
                    timestamps=tuple(m["timestamp"] for m in ordered),
                )
            )

    random.Random(seed).shuffle(packets)
    return packets[:n]


def build_synthetic_mailbox_packets(generated_path: Path, condition: str) -> list[Packet]:
    """See this module's docstring for why (condition, archetype) is the
    grouping key: it is the only real per-message identity the current
    one-shot generation harness attaches, not a stand-in for a real
    multi-day timeline."""
    rows = []
    with generated_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["condition"] == condition and d["text"]:
                rows.append(d)

    by_archetype: dict[str, list[dict]] = {}
    for r in rows:
        by_archetype.setdefault(r.get("archetype") or "_no_archetype", []).append(r)

    packets: list[Packet] = []
    for key, msgs in by_archetype.items():
        if key == "_no_archetype":
            # L-base carries no persona identity at all -- chunking into
            # groups of 4 is an arbitrary partition, not a meaningful
            # "sender," and is only done so L-base has any mailbox-scale
            # row at all rather than none.
            for i in range(0, len(msgs), 4):
                chunk = msgs[i : i + 4]
                if len(chunk) >= 2:
                    packets.append(_synthetic_packet(condition, f"{key}:{i}", chunk))
        elif len(msgs) >= 2:
            packets.append(_synthetic_packet(condition, key, msgs))
    return packets


def _synthetic_packet(condition: str, key: str, rows: list[dict]) -> Packet:
    return Packet(
        packet_id=f"mailbox:synthetic:{condition}:{key}",
        unit="mailbox",
        texts=tuple(r["text"] for r in rows),
        # the skeleton harness never names a real recipient, only a role
        recipients=tuple(("a colleague",) for _ in rows),
        timestamps=tuple(None for _ in rows),
    )


def build_synthetic_mailbox_packets_from_timeline(
    generated_path: Path, condition: str, *, min_messages: int = 3
) -> list[Packet]:
    """Mailbox packets with REAL timing and REAL (if synthetic) recipient
    identity, built from simulator/evaluation/extended_timeline_realization.py's
    live output (e.g. calibration/generated/extended_timeline_mailbox.jsonl) --
    the fix for build_synthetic_mailbox_packets' honestly-flagged proxy
    (grouped by (condition, archetype), zero elapsed time, one recipient
    role always "a colleague").

    Grouped by (group_id, sender), NOT (condition, sender) alone: the
    generation harness draws sender/recipient names from a small fixed
    roster (simulator/evaluation/extended_timeline_realization.py's
    _ROSTER_NAMES) independently per group, so "casey@synthetic-group.local"
    in one group and in another are different synthetic individuals who
    happen to share a name -- merging across groups by email alone would
    silently combine two different people's messages into one fabricated
    "mailbox." Scoping to (group_id, sender) keeps each packet's messages
    genuinely from one simulated individual's own timeline.

    Returns [] if the file doesn't exist yet or has no rows for this
    condition -- same convention as build_synthetic_group_packets."""
    if not generated_path.exists():
        return []
    by_group_sender: dict[tuple[str, str], list[dict]] = {}
    with generated_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["condition"] == condition and d.get("text"):
                by_group_sender.setdefault((d["group_id"], d["sender"]), []).append(d)

    packets = []
    for (gid, sender), rows in by_group_sender.items():
        if len(rows) < min_messages:
            continue
        ordered = sorted(rows, key=lambda r: r["timestamp"])
        packets.append(
            Packet(
                packet_id=f"mailbox:synthetic-timeline:{gid}:{sender}",
                unit="mailbox",
                texts=tuple(r["text"] for r in ordered),
                recipients=tuple(tuple(r["recipients"]) for r in ordered),
                timestamps=tuple(r["timestamp"] for r in ordered),
            )
        )
    return packets


def build_synthetic_group_packets(generated_path: Path, condition: str) -> list[Packet]:
    """Group-window packets from simulator/evaluation/
    extended_timeline_realization.py's live multi-agent generation output
    (calibration/generated/extended_timeline.jsonl by default) -- NOT from
    controlled_realization.jsonl, which has no group_id/real recipients/
    real timestamps at all. Returns [] if the file doesn't exist yet or has
    no rows for this condition, so callers can treat "not generated yet"
    and "no groups for this condition" identically rather than crashing."""
    if not generated_path.exists():
        return []
    by_group: dict[str, list[dict]] = {}
    with generated_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["condition"] == condition and d.get("text"):
                by_group.setdefault(d["group_id"], []).append(d)

    packets = []
    for gid, rows in by_group.items():
        ordered = sorted(rows, key=lambda r: r["timestamp"])
        packets.append(
            Packet(
                packet_id=f"group:synthetic:{gid}",
                unit="group",
                texts=tuple(r["text"] for r in ordered),
                recipients=tuple(tuple(r["recipients"]) for r in ordered),
                timestamps=tuple(r["timestamp"] for r in ordered),
            )
        )
    return packets
