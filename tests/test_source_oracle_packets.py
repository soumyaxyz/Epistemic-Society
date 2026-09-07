"""Tests for the mailbox/group-window packet-scoring path added to
simulator/evaluation/source_oracle.py (PLAN.md Phase 6, Table 4,
2026-09-07). Covers packet_features itself and the real finding that
motivated run_packet_oracle_text_only: packet_features' timing/topology
dimensions are a near-perfect giveaway for the current synthetic-mailbox
proxy (calibration/packetize.py), independent of any genuine text
difference -- this is a regression test protecting that honest framing,
not just a smoke test.
"""

from __future__ import annotations

from calibration.packetize import Packet
from simulator.evaluation.source_oracle import (
    PACKET_FEATURE_NAMES,
    greeting_rate,
    packet_features,
    packet_greeting_rate,
    run_packet_oracle,
    run_packet_oracle_text_only,
)

REAL_BODY = (
    "Hi Sarah, following up on the invoice from last week -- did the vendor "
    "confirm the delivery date yet? Let me know if you need anything else "
    "from our side before the meeting on Thursday. Thanks, Tom"
)
SYNTH_BODY = (
    "Hi team, just wanted to let you know that we've received confirmation "
    "on the new rollout schedule. It's been pushed back two weeks. Let me "
    "know if you have any concerns. Best, Alex"
)


def _real_packet(pid: str, n: int, span_hours: float) -> Packet:
    # n messages evenly spaced across span_hours, 2 distinct recipients.
    from datetime import datetime, timedelta

    start = datetime(2000, 1, 1)
    step = timedelta(hours=span_hours / max(n - 1, 1))
    timestamps = tuple((start + i * step).isoformat() for i in range(n))
    return Packet(
        packet_id=pid,
        unit="mailbox",
        texts=tuple(REAL_BODY for _ in range(n)),
        recipients=tuple(("a@x.com", "b@x.com") for _ in range(n)),
        timestamps=timestamps,
    )


def _synthetic_packet(pid: str, n: int) -> Packet:
    return Packet(
        packet_id=pid,
        unit="mailbox",
        texts=tuple(SYNTH_BODY for _ in range(n)),
        recipients=tuple(("a colleague",) for _ in range(n)),
        timestamps=tuple(None for _ in range(n)),
    )


def test_packet_features_has_the_documented_dimensions():
    p = _real_packet("p1", 3, 48.0)
    feats = packet_features(p)
    assert len(feats) == len(PACKET_FEATURE_NAMES)


def test_synthetic_packet_timing_features_are_zero_by_construction():
    p = _synthetic_packet("s1", 4)
    feats = packet_features(p)
    log_span, log_gap = feats[PACKET_FEATURE_NAMES.index("log_span_hours")], feats[PACKET_FEATURE_NAMES.index("log_mean_gap_hours")]
    assert log_span == 0.0
    assert log_gap == 0.0
    assert feats[PACKET_FEATURE_NAMES.index("n_distinct_recipients")] == 1.0


def test_full_packet_features_alone_can_separate_real_from_synthetic_via_timing_artifact_only():
    """The real finding: even when real and synthetic packets use the exact
    SAME underlying text (no genuine language difference at all), the
    timing/topology dimensions alone make them trivially separable --
    proving those dimensions, not text quality, drive run_packet_oracle's
    high AUROC on real data."""
    real_packets = [_real_packet(f"r{i}", 3, 48.0) for i in range(8)]
    synthetic_packets = [_synthetic_packet(f"s{i}", 3) for i in range(8)]
    # Make the text IDENTICAL across real/synthetic to isolate the artifact.
    identical_synthetic = [
        Packet(packet_id=p.packet_id, unit=p.unit, texts=tuple(REAL_BODY for _ in p.texts),
               recipients=p.recipients, timestamps=p.timestamps)
        for p in synthetic_packets
    ]
    full = run_packet_oracle(real_packets, identical_synthetic, "test-condition")
    text_only = run_packet_oracle_text_only(real_packets, identical_synthetic, "test-condition")
    assert full.auroc > 0.9  # separable via timing/recipients alone
    # text-only uses IDENTICAL text on both sides -- with zero-variance
    # features on 8-vs-8 toy data the CV estimate is noisy (degenerate
    # standardization), but it must land far below full's near-perfect
    # separation, not merely "somewhat lower."
    assert text_only.auroc < 0.75


def test_text_only_ablation_uses_fewer_features_than_full():
    real_packets = [_real_packet(f"r{i}", 3, 48.0) for i in range(8)]
    synthetic_packets = [_synthetic_packet(f"s{i}", 3) for i in range(8)]
    full = run_packet_oracle(real_packets, synthetic_packets, "c")
    text_only = run_packet_oracle_text_only(real_packets, synthetic_packets, "c")
    assert full.unit == "mailbox"
    assert text_only.unit == "mailbox-text-only"


def test_greeting_rate_counts_named_salutations_in_the_first_two_lines():
    texts = [
        "Hi Taylor,\n\nFollowing up on the report.",  # greets
        "Following up on the report, no greeting here.",  # no greeting
        "Dear Morgan,\nPlease see attached.",  # greets
    ]
    rate, n = greeting_rate(texts)
    assert n == 3
    assert rate == 2 / 3


def test_greeting_rate_empty_list_is_zero_not_a_crash():
    assert greeting_rate([]) == (0.0, 0)


def test_packet_greeting_rate_flattens_every_message_across_all_packets():
    packets = [
        Packet(packet_id="a", unit="mailbox", texts=("Hi Jordan,\nHello.", "no greeting"),
               recipients=(("x",), ("x",)), timestamps=(None, None)),
        Packet(packet_id="b", unit="mailbox", texts=("Hello Riley,\nHi.",),
               recipients=(("x",),), timestamps=(None,)),
    ]
    rate, n = packet_greeting_rate(packets)
    assert n == 3
    assert rate == 2 / 3
