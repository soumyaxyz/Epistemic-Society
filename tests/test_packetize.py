"""Tests for calibration/packetize.py (E3/E4 mailbox/group-window packet
construction, PLAN.md Phase 6 Table 4). Builds small fixture jsonl files
per test rather than touching the real multi-GB corpus files.
"""

from __future__ import annotations

import json

from calibration.packetize import (
    Packet,
    build_real_group_packets,
    build_real_mailbox_packets,
    build_synthetic_group_packets,
    build_synthetic_mailbox_packets,
    build_synthetic_mailbox_packets_from_timeline,
)


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))


def _msg(mid, sender, ts, body="hello world this is a real message body", recipients=("b@x.com",)):
    return {
        "message_id": mid,
        "sender": sender,
        "recipients": list(recipients),
        "timestamp": ts,
        "subject": "",
        "body": body,
        "thread_id": mid,
        "source_corpus": "enron",
    }


def test_mailbox_packets_group_one_senders_messages_within_a_window(tmp_path):
    messages_path = tmp_path / "messages.jsonl"
    manifest_path = tmp_path / "manifest.jsonl"

    _write_jsonl(
        messages_path,
        [
            _msg("m1", "alice@x.com", "2000-01-01T00:00:00+00:00"),
            _msg("m2", "alice@x.com", "2000-01-05T00:00:00+00:00"),
            _msg("m3", "alice@x.com", "2000-01-10T00:00:00+00:00"),
            # 40 days later -- outside a 30-day window from m1, starts a new one
            _msg("m4", "alice@x.com", "2000-02-20T00:00:00+00:00"),
            _msg("m5", "bob@x.com", "2000-01-01T00:00:00+00:00"),  # bob has only 1 -- below min_messages
        ],
    )
    _write_jsonl(manifest_path, [{"message_id": f"m{i}", "source_corpus": "enron", "split": "A-train"} for i in range(1, 6)])

    packets = build_real_mailbox_packets(
        messages_path, manifest_path, "enron", window_days=30, min_messages=3, n=10
    )
    assert len(packets) == 1  # only alice's first-3-messages window qualifies
    p = packets[0]
    assert p.unit == "mailbox"
    assert p.n_messages == 3
    assert p.span_hours == 9 * 24  # Jan 1 -> Jan 10


def test_mailbox_packets_excluded_when_not_in_a_train_split(tmp_path):
    messages_path = tmp_path / "messages.jsonl"
    manifest_path = tmp_path / "manifest.jsonl"
    _write_jsonl(
        messages_path,
        [_msg(f"m{i}", "alice@x.com", f"2000-01-0{i}T00:00:00+00:00") for i in range(1, 4)],
    )
    # None of these are tagged A-train -- leakage guard.
    _write_jsonl(manifest_path, [{"message_id": f"m{i}", "source_corpus": "enron", "split": "G-train"} for i in range(1, 4)])

    packets = build_real_mailbox_packets(messages_path, manifest_path, "enron", min_messages=3, n=10)
    assert packets == []


def test_mailbox_packets_split_parameter_selects_g_dev_instead_of_a_train(tmp_path):
    """simulator/evaluation/adversarial_development.py depends on this:
    passing split="G-dev" must pick up G-dev-tagged messages instead of
    the default A-train, with no other behavior change."""
    messages_path = tmp_path / "messages.jsonl"
    manifest_path = tmp_path / "manifest.jsonl"
    _write_jsonl(messages_path, [_msg(f"m{i}", "alice@x.com", f"2000-01-0{i}T00:00:00+00:00") for i in range(1, 4)])
    _write_jsonl(manifest_path, [{"message_id": f"m{i}", "source_corpus": "enron", "split": "G-dev"} for i in range(1, 4)])

    assert build_real_mailbox_packets(messages_path, manifest_path, "enron", min_messages=3, n=10) == []
    dev_packets = build_real_mailbox_packets(
        messages_path, manifest_path, "enron", split="G-dev", min_messages=3, n=10
    )
    assert len(dev_packets) == 1
    assert dev_packets[0].n_messages == 3


def test_group_packets_respect_size_bounds(tmp_path):
    messages_path = tmp_path / "messages.jsonl"
    manifest_path = tmp_path / "manifest.jsonl"
    groups_path = tmp_path / "groups.jsonl"

    # Group "g1": 4 messages (within [3,30]) -- kept. Group "g2": 1 message -- dropped (too small).
    msgs = [_msg(f"m{i}", f"s{i}@x.com", "2000-01-01T00:00:00+00:00") for i in range(1, 6)]
    _write_jsonl(messages_path, msgs)
    _write_jsonl(manifest_path, [{"message_id": m["message_id"], "source_corpus": "enron", "split": "A-train"} for m in msgs])
    _write_jsonl(
        groups_path,
        [{"message_id": f"m{i}", "group_id": "g1"} for i in range(1, 5)] + [{"message_id": "m5", "group_id": "g2"}],
    )

    packets = build_real_group_packets(messages_path, manifest_path, groups_path, "enron", min_size=3, max_size=30, n=10)
    assert len(packets) == 1
    assert packets[0].unit == "group"
    assert packets[0].n_messages == 4


def test_synthetic_mailbox_packets_group_by_condition_and_archetype(tmp_path):
    generated_path = tmp_path / "generated.jsonl"
    rows = (
        [{"condition": "L-arch", "archetype": "apache_maintainer", "text": f"msg{i}"} for i in range(3)]
        + [{"condition": "L-arch", "archetype": "apache_newcomer", "text": "single message, dropped"}]
        + [{"condition": "L-base", "archetype": None, "text": f"base{i}"} for i in range(6)]
    )
    _write_jsonl(generated_path, rows)

    arch_packets = build_synthetic_mailbox_packets(generated_path, "L-arch")
    # apache_newcomer has only 1 message -- below the >=2 threshold, excluded.
    assert len(arch_packets) == 1
    assert arch_packets[0].n_messages == 3
    assert arch_packets[0].timestamps == (None, None, None)  # no elapsed time, by construction

    base_packets = build_synthetic_mailbox_packets(generated_path, "L-base")
    # No archetype identity at all -- chunked into groups of 4: [0:4], [4:6] (dropped, <2 is false, size 2 kept)
    assert len(base_packets) == 2
    assert sum(p.n_messages for p in base_packets) == 6


def test_synthetic_group_packets_return_empty_when_file_missing(tmp_path):
    assert build_synthetic_group_packets(tmp_path / "does_not_exist.jsonl", "L-base") == []


def test_synthetic_group_packets_group_by_group_id_with_real_timing_and_recipients(tmp_path):
    generated_path = tmp_path / "extended_timeline.jsonl"
    rows = [
        {
            "condition": "L-arch",
            "group_id": "L-arch:group0",
            "message_id": f"L-arch:group0:m{i}",
            "sender": "jordan@synthetic-group.local",
            "recipients": ["taylor@synthetic-group.local"],
            "timestamp": f"2030-01-0{i+1}T09:00:00",
            "text": f"message {i}",
        }
        for i in range(3)
    ] + [
        {
            "condition": "L-arch",
            "group_id": "L-arch:group1",
            "message_id": "L-arch:group1:m0",
            "sender": "casey@synthetic-group.local",
            "recipients": ["riley@synthetic-group.local", "morgan@synthetic-group.local"],
            "timestamp": "2030-02-01T09:00:00",
            "text": "another group's message",
        }
    ]
    _write_jsonl(generated_path, rows)

    packets = build_synthetic_group_packets(generated_path, "L-arch")
    assert len(packets) == 2
    group0 = next(p for p in packets if p.n_messages == 3)
    assert group0.unit == "group"
    assert group0.span_hours == 48.0  # Jan 1 -> Jan 3
    assert group0.n_distinct_recipients == 1

    other_condition = build_synthetic_group_packets(generated_path, "L-base")
    assert other_condition == []


def test_synthetic_mailbox_packets_from_timeline_scope_by_group_and_sender_not_condition(tmp_path):
    generated_path = tmp_path / "extended_timeline_mailbox.jsonl"
    rows = (
        # "casey" in group0: 3 messages -- kept.
        [
            {
                "condition": "L-arch",
                "group_id": "L-arch:group0",
                "sender": "casey@synthetic-group.local",
                "recipients": ["riley@synthetic-group.local"],
                "timestamp": f"2030-01-0{i+1}T09:00:00",
                "text": f"group0 casey msg {i}",
            }
            for i in range(3)
        ]
        # "casey" in group1 (a DIFFERENT synthetic person, same generic name): only 2 messages -- dropped.
        + [
            {
                "condition": "L-arch",
                "group_id": "L-arch:group1",
                "sender": "casey@synthetic-group.local",
                "recipients": ["morgan@synthetic-group.local"],
                "timestamp": f"2030-02-0{i+1}T09:00:00",
                "text": f"group1 casey msg {i}",
            }
            for i in range(2)
        ]
    )
    _write_jsonl(generated_path, rows)

    packets = build_synthetic_mailbox_packets_from_timeline(generated_path, "L-arch", min_messages=3)
    assert len(packets) == 1  # group1's casey has only 2 -- below threshold
    assert packets[0].n_messages == 3
    # Not silently merged across groups: span is within group0's 3 days, not stretched to group1's dates.
    assert packets[0].span_hours == 48.0
    assert all("group0" in t for t in packets[0].texts)


def test_synthetic_mailbox_packets_from_timeline_empty_when_file_missing(tmp_path):
    assert build_synthetic_mailbox_packets_from_timeline(tmp_path / "nope.jsonl", "L-base") == []


def test_packet_joint_text_and_recipient_properties():
    p = Packet(
        packet_id="x",
        unit="mailbox",
        texts=("hello", "world"),
        recipients=(("a@x.com",), ("a@x.com", "b@x.com")),
        timestamps=("2000-01-01T00:00:00+00:00", "2000-01-02T00:00:00+00:00"),
    )
    assert p.joint_text == "hello\n\nworld"
    assert p.n_distinct_recipients == 2
    assert p.span_hours == 24.0
    assert p.mean_gap_hours == 24.0
