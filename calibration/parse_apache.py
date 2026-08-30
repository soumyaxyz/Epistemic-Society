"""Apache mailing-list archive parser -> unified Message schema (PLAN.md
Phase 5.1, docs/persona_distillation_plan.md pipeline step 1).

Input: mbox files under data/raw/apache/<list>/ (one per month, as downloaded
via docs/dataset_audit.md's documented mbox API). Unlike Enron, these carry
real References/In-Reply-To headers, so thread_id here is the actual thread
root's Message-ID (hashed), not a subject heuristic -- a message with no
References/In-Reply-To is itself a thread root; a reply's thread_id is
derived from the first entry in its References chain, which resolves to the
same hash as that root message's own thread_id.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mailbox
import sys
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Iterator

from calibration._mail_utils import (
    _raw_header,
    clean_message_id,
    extract_addresses,
    extract_body,
    parse_timestamp,
)
from calibration.schema import Message


def derive_thread_id(msg) -> str:
    # try/except + _raw_header fallback, and errors="replace" on every
    # encode(): References/In-Reply-To are exactly the kind of header that
    # trips stdlib's structured parser or leaves lone surrogates on real
    # mail (see _mail_utils._raw_header's docstring and
    # dependency_groups.py's _hash_line -- both hit on this same corpus,
    # 2026-08-29).
    try:
        refs_raw = msg.get("references", "")
    except Exception:
        refs_raw = _raw_header(msg, "references") or ""
    refs = str(refs_raw).split()
    if refs:
        root = refs[0].strip().strip("<>")
        if root:
            return hashlib.sha1(root.encode("utf-8", errors="replace")).hexdigest()[:16]
    try:
        in_reply_to_raw = msg.get("in-reply-to", "")
    except Exception:
        in_reply_to_raw = _raw_header(msg, "in-reply-to") or ""
    in_reply_to = str(in_reply_to_raw).strip().strip("<>")
    if in_reply_to:
        return hashlib.sha1(in_reply_to.encode("utf-8", errors="replace")).hexdigest()[:16]
    return hashlib.sha1(clean_message_id(msg).encode("utf-8", errors="replace")).hexdigest()[:16]


def _policy_default_factory(f):
    return BytesParser(policy=policy.default).parse(f)


def parse_mbox_file(path: Path) -> Iterator[Message]:
    mbox = mailbox.mbox(str(path), factory=_policy_default_factory, create=False)
    try:
        for msg in mbox:
            record = _to_message(msg)
            if record is not None:
                yield record
    finally:
        mbox.close()


def _to_message(msg) -> Message | None:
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
        thread_id=derive_thread_id(msg),
        source_corpus="apache",
    )


def iter_mbox_files(root: Path) -> Iterator[Path]:
    yield from sorted(root.rglob("*.mbox"))


def parse_apache_corpus(root: Path, limit: int | None = None) -> list[Message]:
    """Parse every .mbox file under root, de-duplicated by message_id."""
    seen: dict[str, Message] = {}
    for path in iter_mbox_files(root):
        for record in parse_mbox_file(path):
            if limit is not None and len(seen) >= limit:
                return sorted(seen.values(), key=lambda m: m.timestamp)
            if record.message_id in seen:
                continue
            seen[record.message_id] = record
    return sorted(seen.values(), key=lambda m: m.timestamp)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/apache"))
    parser.add_argument("--out", type=Path, default=Path("calibration/processed/apache_messages.jsonl"))
    parser.add_argument("--limit", type=int, default=None, help="cap on unique messages, for a quick smoke run")
    args = parser.parse_args()

    messages = parse_apache_corpus(args.root, limit=args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for m in messages:
            f.write(json.dumps(m.to_dict()) + "\n")

    print(f"parsed {len(messages)} unique messages -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
