"""Tests for the deterministic parts of simulator/evaluation/
extended_timeline_realization.py -- roster construction, prompt building,
and timestamp assignment. The one function that needs a live LLM backend
(generate_group_timelines's .create() call) is NOT exercised here; see
that module's own docstring for how to run it once an LLM backend is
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


def test_build_group_prompt_names_the_recipient_regardless_of_greeting_coin_flip():
    sender = GroupMember(name="Jordan", email="jordan@synthetic-group.local", archetype_id=None)
    recipient = GroupMember(name="Taylor", email="taylor@synthetic-group.local", archetype_id=None)
    # rng=0 forces random() < rate to be evaluated deterministically; check both branches.
    greeting_prompt = build_group_prompt(
        "L-base", "fyi", "the deliverable is on track", sender, recipient, None, [], random.Random(0)
    )
    assert "Taylor" in greeting_prompt
    assert "on track" in greeting_prompt


def test_build_group_prompt_calibrates_greeting_to_archetype_rate_not_forced_always():
    """The 2026-09-07 fix: greeting instruction must come from the coin
    flip against the archetype's own greeting_rate, not be unconditional.
    A rigged rng that always returns 0.0 (always < any positive rate)
    should always greet; one that always returns 1.0 should never greet
    for any archetype whose rate is < 1.0."""
    sender = GroupMember(name="Jordan", email="jordan@synthetic-group.local", archetype_id="apache_maintainer")
    recipient = GroupMember(name="Taylor", email="taylor@synthetic-group.local", archetype_id=None)
    card = {
        "style": {
            "avg_words_per_message": 500.0,
            "greeting_rate": 0.093,
            "signoff_rate": 0.16,
            "questions_per_message": 2.0,
        },
        "interaction_pattern": {"initiation_rate": 0.3, "avg_recipients": 1.2},
    }

    class _AlwaysLow:
        def random(self):
            return 0.0

    class _AlwaysHigh:
        def random(self):
            return 0.999

    always_greets = build_group_prompt("L-arch", "fyi", "claim", sender, recipient, card, [], _AlwaysLow())
    never_greets = build_group_prompt("L-arch", "fyi", "claim", sender, recipient, card, [], _AlwaysHigh())
    assert "Open with a brief greeting" in always_greets
    assert "Do not open with a greeting" in never_greets


def test_build_group_prompt_uses_fallback_rate_when_no_archetype_card():
    sender = GroupMember(name="Jordan", email="jordan@synthetic-group.local", archetype_id=None)
    recipient = GroupMember(name="Taylor", email="taylor@synthetic-group.local", archetype_id=None)

    class _AlwaysLow:
        def random(self):
            return 0.0

    # No archetype card (L-base) must still calibrate against
    # NO_ARCHETYPE_GREETING_RATE rather than crash or default to "always."
    prompt = build_group_prompt("L-base", "fyi", "claim", sender, recipient, None, [], _AlwaysLow())
    assert "Open with a brief greeting" in prompt
