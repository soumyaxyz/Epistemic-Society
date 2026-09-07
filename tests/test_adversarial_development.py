"""Tests for simulator/evaluation/adversarial_development.py -- the
ratified, disciplined dev-auditor pattern (PLAN.md item 2, 2026-09-07).
The property under test is the invariant itself: this module must make
"iterate against D_G-dev" the easy path and "accidentally touch A-train/
final" hard, not just document it in prose.
"""

from __future__ import annotations

import json

import pytest

from simulator.evaluation.adversarial_development import (
    DEV_SPLIT,
    LOCKED_SPLIT,
    SEALED_SPLIT,
    assert_dev_split,
    build_dev_mailbox_packets,
    load_dev_reference,
)


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))


def test_assert_dev_split_accepts_dev_split():
    assert_dev_split(DEV_SPLIT)  # must not raise


def test_assert_dev_split_rejects_locked_split():
    with pytest.raises(ValueError, match="locked oracle"):
        assert_dev_split(LOCKED_SPLIT)


def test_assert_dev_split_rejects_sealed_split():
    with pytest.raises(ValueError, match="sealed"):
        assert_dev_split(SEALED_SPLIT)


def test_assert_dev_split_rejects_arbitrary_string():
    with pytest.raises(ValueError):
        assert_dev_split("G-train")


def test_load_dev_reference_only_ever_reads_g_dev(tmp_path):
    messages_path = tmp_path / "messages.jsonl"
    manifest_path = tmp_path / "manifest.jsonl"
    _write_jsonl(
        messages_path,
        [
            {"message_id": "dev1", "body": "this is a real dev message with enough words", "sender": "a@x.com",
             "recipients": ["b@x.com"], "timestamp": "2000-01-01T00:00:00", "subject": "", "thread_id": "t1",
             "source_corpus": "enron"},
            {"message_id": "locked1", "body": "this is a locked-split message with enough words", "sender": "a@x.com",
             "recipients": ["b@x.com"], "timestamp": "2000-01-01T00:00:00", "subject": "", "thread_id": "t2",
             "source_corpus": "enron"},
        ],
    )
    _write_jsonl(
        manifest_path,
        [
            {"message_id": "dev1", "source_corpus": "enron", "split": "G-dev"},
            {"message_id": "locked1", "source_corpus": "enron", "split": "A-train"},
        ],
    )
    texts = load_dev_reference(messages_path, manifest_path, "enron", n=10)
    assert texts == ["this is a real dev message with enough words"]


def test_build_dev_mailbox_packets_uses_g_dev_not_a_train(tmp_path):
    messages_path = tmp_path / "messages.jsonl"
    manifest_path = tmp_path / "manifest.jsonl"
    _write_jsonl(
        messages_path,
        [
            {"message_id": f"m{i}", "body": f"dev message body number {i}", "sender": "alice@x.com",
             "recipients": ["b@x.com"], "timestamp": f"2000-01-0{i}T00:00:00", "subject": "", "thread_id": f"t{i}",
             "source_corpus": "enron"}
            for i in range(1, 4)
        ],
    )
    _write_jsonl(manifest_path, [{"message_id": f"m{i}", "source_corpus": "enron", "split": "G-dev"} for i in range(1, 4)])
    packets = build_dev_mailbox_packets(messages_path, manifest_path, "enron", min_messages=3, n=10)
    assert len(packets) == 1
    assert packets[0].n_messages == 3
