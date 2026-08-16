"""Tests for the Apache mbox parser (PLAN.md Phase 5.1)."""

from __future__ import annotations

from pathlib import Path

from calibration.parse_apache import parse_apache_corpus, parse_mbox_file

ROOT_MESSAGE = """From dev-return-1-archive@httpd.apache.org  Tue Jan  2 08:00:00 2024
Message-ID: <root@apache.org>
Date: Tue, 2 Jan 2024 08:00:00 -0500
From: Alice Example <alice@apache.org>
To: dev@httpd.apache.org
Subject: Question about proxy_balancer_method
Content-Type: text/plain; charset=utf-8

Does anyone know how age is computed here?
"""

REPLY_MESSAGE = """From dev-return-2-archive@httpd.apache.org  Tue Jan  2 08:47:01 2024
Message-ID: <reply@apache.org>
Date: Tue, 2 Jan 2024 08:47:01 -0500
From: Bob Example <bob@apache.org>
To: dev@httpd.apache.org
Subject: Re: Question about proxy_balancer_method
References: <root@apache.org>
Content-Type: text/plain; charset=utf-8

It's computed from the last-access timestamp.
"""


def _write_mbox(path: Path, name: str, *messages: str) -> Path:
    f = path / name
    f.write_text("\n".join(messages), encoding="utf-8")
    return f


def test_parse_mbox_file_extracts_unified_fields(tmp_path):
    mbox_path = _write_mbox(tmp_path, "dev.mbox", ROOT_MESSAGE)

    records = list(parse_mbox_file(mbox_path))

    assert len(records) == 1
    record = records[0]
    assert record.message_id == "root@apache.org"
    assert record.sender == "alice@apache.org"
    assert record.recipients == ("dev@httpd.apache.org",)
    assert record.subject == "Question about proxy_balancer_method"
    assert "age is computed" in record.body
    assert record.source_corpus == "apache"


def test_reply_thread_id_matches_root_thread_id(tmp_path):
    mbox_path = _write_mbox(tmp_path, "dev.mbox", ROOT_MESSAGE, REPLY_MESSAGE)

    records = {r.message_id: r for r in parse_mbox_file(mbox_path)}

    assert records["root@apache.org"].thread_id == records["reply@apache.org"].thread_id


def test_parse_apache_corpus_deduplicates_across_files(tmp_path):
    _write_mbox(tmp_path, "jan.mbox", ROOT_MESSAGE)
    _write_mbox(tmp_path, "jan_copy.mbox", ROOT_MESSAGE)  # re-downloaded/overlapping file

    messages = parse_apache_corpus(tmp_path)

    assert len(messages) == 1
    assert messages[0].message_id == "root@apache.org"


def test_parse_apache_corpus_respects_limit(tmp_path):
    msgs = []
    for i in range(5):
        msgs.append(ROOT_MESSAGE.replace("root@apache.org", f"msg{i}@apache.org"))
    _write_mbox(tmp_path, "many.mbox", *msgs)

    messages = parse_apache_corpus(tmp_path, limit=2)

    assert len(messages) == 2
