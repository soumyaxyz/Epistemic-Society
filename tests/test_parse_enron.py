"""Tests for the Enron maildir parser (PLAN.md Phase 5.1)."""

from __future__ import annotations

from pathlib import Path

from calibration.parse_enron import derive_thread_id, parse_enron_corpus, parse_message_file

RAW_MESSAGE = b"""Message-ID: <1.example@thyme>
Date: Wed, 13 Dec 2000 07:04:00 -0800 (PST)
From: phillip.allen@enron.com
To: christi.nicolay@enron.com, james.steffes@enron.com
Cc: pallen@enron.com
Subject: Re: Budget review
Mime-Version: 1.0
Content-Type: text/plain; charset=us-ascii
Content-Transfer-Encoding: 7bit

Let's meet Thursday.
"""

MALFORMED_MESSAGE = b"""From: nobody
Subject: no date, no message-id, unusable

body
"""


def _write(path: Path, name: str, raw: bytes) -> Path:
    f = path / name
    f.write_bytes(raw)
    return f


def test_parse_message_file_extracts_unified_fields(tmp_path):
    path = _write(tmp_path, "msg1", RAW_MESSAGE)

    record = parse_message_file(path)

    assert record is not None
    assert record.message_id == "1.example@thyme"
    assert record.sender == "phillip.allen@enron.com"
    assert record.recipients == (
        "christi.nicolay@enron.com",
        "james.steffes@enron.com",
        "pallen@enron.com",
    )
    assert record.subject == "Re: Budget review"
    assert "Thursday" in record.body
    assert record.source_corpus == "enron"
    assert record.timestamp.startswith("2000-12-13")


def test_parse_message_file_returns_none_for_missing_required_fields(tmp_path):
    path = _write(tmp_path, "bad", MALFORMED_MESSAGE)

    assert parse_message_file(path) is None


def test_thread_id_ignores_reply_prefix_and_case():
    a = derive_thread_id("Budget review", "id-a")
    b = derive_thread_id("Re: Re: budget review", "id-b")
    c = derive_thread_id("Something else", "id-c")

    assert a == b
    assert a != c


def test_parse_enron_corpus_deduplicates_by_message_id(tmp_path):
    custodian_a = tmp_path / "allen-p" / "sent"
    custodian_a.mkdir(parents=True)
    custodian_b = tmp_path / "nicolay-c" / "inbox"
    custodian_b.mkdir(parents=True)

    _write(custodian_a, "1.", RAW_MESSAGE)
    _write(custodian_b, "1.", RAW_MESSAGE)  # same message, copied into recipient's mailbox

    messages = parse_enron_corpus(tmp_path)

    assert len(messages) == 1
    assert messages[0].message_id == "1.example@thyme"


def test_parse_enron_corpus_respects_limit(tmp_path):
    folder = tmp_path / "allen-p" / "sent"
    folder.mkdir(parents=True)
    for i in range(5):
        raw = RAW_MESSAGE.replace(b"1.example@thyme", f"{i}.example@thyme".encode())
        _write(folder, str(i), raw)

    messages = parse_enron_corpus(tmp_path, limit=2)

    assert len(messages) == 2
