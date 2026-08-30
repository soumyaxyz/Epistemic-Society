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


def _raw_header(msg: EmailMessage, header_name: str) -> str | None:
    """Header text as originally written, bypassing policy-based structured
    parsing entirely (None if the header isn't present at all).

    Real-world mail regularly sends Python's stdlib email._header_value_parser
    into an error-recovery path that itself raises an uncaught IndexError/
    TypeError rather than the documented HeaderParseError -- a garbled
    address list (Enron, 2026-08-29: truncated local-parts like
    ".costa@enron.com") and a malformed Message-ID (Apache, 2026-08-29) have
    both hit this, in two different stdlib functions. Retrying msg.get()
    inside an except block doesn't help, since that re-triggers the exact
    same parse. raw_items() never invokes header_fetch_parse, so it can't
    hit that code path at all -- use this as the fallback wherever a header
    is read for our own re-parsing rather than needing stdlib's structured
    object."""
    name_lower = header_name.lower()
    for name, value in msg.raw_items():
        if name.lower() == name_lower:
            return str(value)
    return None


def extract_addresses(msg: EmailMessage, header_name: str) -> tuple[str, ...]:
    """Structured address parsing via policy.default's header registry when
    available (handles "Display Name <addr>, ..." correctly), falling back
    to a naive comma split for headers that fail structured parsing -- see
    _raw_header for why the fallback can't just call msg.get() again."""
    try:
        header = msg.get(header_name)
        if header is not None:
            addresses = getattr(header, "addresses", None)
            if addresses:
                return tuple(a.addr_spec.lower() for a in addresses if a.addr_spec)
    except Exception:
        pass
    raw = _raw_header(msg, header_name) or ""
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
        try:
            return payload.decode(charset, errors="replace")
        except LookupError:
            # A charset name the declaring client made up (real example from
            # the Apache corpus, 2026-08-29: "X-UNKNOWN") isn't a decode
            # error errors="replace" can paper over -- Python raises
            # LookupError before it even gets to decoding a single byte,
            # because the codec itself doesn't exist. utf-8 is the closest
            # thing to a safe universal fallback for real-world mail.
            return payload.decode("utf-8", errors="replace")


def parse_timestamp(msg: EmailMessage) -> str | None:
    """ISO-8601 UTC, or None if the Date header is missing/unparseable --
    callers treat a message with no timestamp as unusable, not a fallback-to-now."""
    try:
        raw = msg.get("date")
    except Exception:
        raw = _raw_header(msg, "date")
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
    try:
        raw = msg.get("message-id", "")
    except Exception:
        # Real example, Apache corpus, 2026-08-29: a malformed Message-ID
        # crashed stdlib's get_obs_local_part with an IndexError. See
        # _raw_header's docstring.
        raw = _raw_header(msg, "message-id") or ""
    return str(raw).strip().strip("<>")
