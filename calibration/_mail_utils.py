"""Shared RFC822 parsing helpers for the corpus parsers (parse_enron.py,
parse_apache.py). Not corpus-specific -- address/body/date extraction is the
same regardless of whether the message came from a maildir file or an mbox.
"""

from __future__ import annotations

import re
from datetime import timezone
from email.message import Message as EmailMessage
from email.utils import parsedate_to_datetime

_REPLY_FWD_PREFIX = re.compile(r"^(re|fw|fwd)\s*:\s*", re.IGNORECASE)


def normalize_subject(subject: str) -> str:
    """Strip repeated Re:/Fw:/Fwd: prefixes and collapse whitespace, so
    "Re: Re: Budget" and "budget" hash to the same thread basis."""
    s = subject.strip()
    while True:
        stripped = _REPLY_FWD_PREFIX.sub("", s)
        if stripped == s:
            break
        s = stripped
    return re.sub(r"\s+", " ", s).strip().lower()


def _clean_address(raw: str) -> str:
    return raw.strip().strip("<>").lower()


def extract_addresses(msg: EmailMessage, header_name: str) -> tuple[str, ...]:
    """Structured address parsing via policy.default's header registry when
    available (handles "Display Name <addr>, ..." correctly), falling back
    to a naive comma split for headers that fail structured parsing."""
    try:
        header = msg.get(header_name)
        if header is not None:
            addresses = getattr(header, "addresses", None)
            if addresses:
                return tuple(a.addr_spec.lower() for a in addresses if a.addr_spec)
    except Exception:
        pass
    raw = str(msg.get(header_name, ""))
    return tuple(_clean_address(a) for a in raw.split(",") if a.strip())


def extract_body(msg: EmailMessage) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and not part.is_multipart():
                return _extract_part_text(part)
        return ""
    return _extract_part_text(msg)


def _extract_part_text(part: EmailMessage) -> str:
    try:
        return part.get_content()
    except Exception:
        payload = part.get_payload(decode=True)
        if payload is None:
            return str(part.get_payload())
        charset = part.get_content_charset() or "utf-8"
        return payload.decode(charset, errors="replace")


def parse_timestamp(msg: EmailMessage) -> str | None:
    """ISO-8601 UTC, or None if the Date header is missing/unparseable --
    callers treat a message with no timestamp as unusable, not a fallback-to-now."""
    raw = msg.get("date")
    if raw is None:
        return None
    dt = getattr(raw, "datetime", None)
    if dt is None:
        try:
            dt = parsedate_to_datetime(str(raw))
        except Exception:
            return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.isoformat() + "Z"
    return dt.astimezone(timezone.utc).isoformat()


def clean_message_id(msg: EmailMessage) -> str:
    return str(msg.get("message-id", "")).strip().strip("<>")
