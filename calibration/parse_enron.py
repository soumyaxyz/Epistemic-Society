"""Enron corpus parser -> unified Message schema (PLAN.md Phase 5.1,
docs/persona_distillation_plan.md pipeline step 1).

Enron's maildir format: one RFC822 file per message, no mbox envelope line,
under data/raw/maildir/<custodian>/<folder>/<n>. The same physical message is
copied into multiple mailbox folders -- a sender's "sent" copy, a recipient's
"inbox"/"all_documents" copy, etc. -- de-duplicated here by Message-ID, first
occurrence in deterministic sorted-path order wins.

Enron messages carry no reliable References/In-Reply-To headers (verified
empirically against the downloaded corpus: zero matches across a full-mailbox
grep for either header), so thread_id here is a normalized-subject heuristic,
not real thread reconstruction. Real thread reconstruction (quoted-descendant
grouping) is docs/dataset_audit.md's canonicalization step, not done here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Iterator

from calibration._mail_utils import (
    clean_message_id,
    extract_addresses,
    extract_body,
    normalize_subject,
    parse_timestamp,
)
from calibration.schema import Message


def derive_thread_id(subject: str, message_id: str) -> str:
    normalized = normalize_subject(subject)
    basis = normalized if normalized else message_id
    # errors="replace": a malformed Subject header can leave lone surrogates
    # in the decoded string (see dependency_groups.py's _hash_line for the
    # same issue hit on the real Apache corpus, 2026-08-29) -- didn't trip
    # on Enron in practice, but the same latent risk is here too.
    return hashlib.sha1(basis.encode("utf-8", errors="replace")).hexdigest()[:16]


def parse_message_file(path: Path) -> Message | None:
    """Parse one raw maildir file into a unified Message, or None if it's
    missing a required field (sender, timestamp, or message-id)."""
    with path.open("rb") as f:
        raw = f.read()
    try:
        msg = BytesParser(policy=policy.default).parsebytes(raw)
    except Exception:
        return None

    message_id = clean_message_id(msg)
    senders = extract_addresses(msg, "from")
    timestamp = parse_timestamp(msg)
    if not message_id or not senders or not timestamp:
        return None

    recipients = extract_addresses(msg, "to") + extract_addresses(msg, "cc")
    subject = str(msg.get("subject", "")).strip()
    body = extract_body(msg)

    return Message(
        message_id=message_id,
        sender=senders[0],
        recipients=tuple(dict.fromkeys(recipients)),
        timestamp=timestamp,
        subject=subject,
        body=body,
        thread_id=derive_thread_id(subject, message_id),
        source_corpus="enron",
    )


def iter_raw_files(maildir_root: Path) -> Iterator[Path]:
    yield from sorted(p for p in maildir_root.rglob("*") if p.is_file())


def parse_enron_corpus(maildir_root: Path, limit: int | None = None) -> list[Message]:
    """Parse the full maildir tree, de-duplicated by message_id."""
    seen: dict[str, Message] = {}
    for path in iter_raw_files(maildir_root):
        if limit is not None and len(seen) >= limit:
            break
        record = parse_message_file(path)
        if record is None or record.message_id in seen:
            continue
        seen[record.message_id] = record
    return sorted(seen.values(), key=lambda m: m.timestamp)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maildir", type=Path, default=Path("data/raw/maildir"))
    parser.add_argument("--out", type=Path, default=Path("calibration/processed/enron_messages.jsonl"))
    parser.add_argument("--limit", type=int, default=None, help="cap on unique messages, for a quick smoke run")
    args = parser.parse_args()

    messages = parse_enron_corpus(args.maildir, limit=args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for m in messages:
            f.write(json.dumps(m.to_dict()) + "\n")

    print(f"parsed {len(messages)} unique messages -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
