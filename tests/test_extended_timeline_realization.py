"""Tests for the deterministic parts of simulator/evaluation/
extended_timeline_realization.py -- roster construction, prompt building,
and timestamp assignment. The one function that needs a live LLM backend
(generate_group_timelines's .create() call) is NOT exercised here; see
that module's own docstring for how to run it once a HPC tunnel is
reachable.
"""

from __future__ import annotations

import random

from simulator.evaluation.extended_timeline_realization import (
    GroupMember,
    _draw_timestamps,
    build_group_prompt,
    build_roster,
)


def test_build_roster_gives_each_member_a_distinct_name_and_email():
    roster = build_roster(["arch_a", "arch_b"], size=5, rng=random.Random(0))
    assert len(roster) == 5
    assert len({m.name for m in roster}) == 5
    assert len({m.email for m in roster}) == 5
    assert all(m.archetype_id in ("arch_a", "arch_b") for m in roster)


def test_build_roster_falls_back_to_generated_names_beyond_the_fixed_list():
    roster = build_roster(["arch_a"], size=20, rng=random.Random(0))
    assert len(roster) == 20
    assert len({m.email for m in roster}) == 20


def test_draw_timestamps_produces_sorted_nonzero_gaps():
    ts = _draw_timestamps(6, window_days=14.0, rng=random.Random(1))
    assert len(ts) == 6
    assert ts == sorted(ts)
    gaps = [(b - a).total_seconds() for a, b in zip(ts, ts[1:])]
    assert all(g > 0 for g in gaps)  # genuinely elapsed time, unlike the mailbox proxy's 0.0


def test_draw_timestamps_single_message_has_no_gap():
    ts = _draw_timestamps(1, window_days=14.0, rng=random.Random(0))
    assert len(ts) == 1


def test_build_group_prompt_names_the_recipient_explicitly():
    sender = GroupMember(name="Jordan", email="jordan@synthetic-group.local", archetype_id=None)
    recipient = GroupMember(name="Taylor", email="taylor@synthetic-group.local", archetype_id=None)
    prompt = build_group_prompt("L-base", "fyi", "the deliverable is on track", sender, recipient, None, [])
    assert "Taylor" in prompt
    assert "on track" in prompt
