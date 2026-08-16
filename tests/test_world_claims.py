"""Tests for WorldState's fluent/claim model (PLAN.md Phase 4.1,
docs/architecture.md Part 1 "Versioned world truth and canonical claims").
Exercises the new structure directly, independent of any scenario: the
truth relation W,t |= c, and that supersession closes a version without
erasing it.
"""

from __future__ import annotations

import pytest

from simulator.engine.world import WORLD_GENESIS, WorldState


def test_claim_holds_from_its_valid_from_time():
    world = WorldState()
    world.add_claim("F1", "the budget was cut", t_from=10.0, e_origin="e1")
    assert not world.holds("F1", 9.0)
    assert world.holds("F1", 10.0)
    assert world.holds("F1", 100.0)


def test_default_t_from_is_world_genesis_zero():
    world = WorldState()
    world.add_claim("F1", "true from the start")
    assert world.holds("F1", 0.0)
    fluent = world.history("F1")[0]
    assert fluent.t_from == 0.0
    assert fluent.e_origin == WORLD_GENESIS


def test_unknown_claim_never_holds():
    world = WorldState()
    assert not world.holds("F-NOPE", 1000.0)


def test_negative_polarity_claim_does_not_hold():
    world = WorldState()
    world.add_claim("F1", "the contract did not slip", polarity=False)
    assert not world.holds("F1", 0.0)


def test_duplicate_claim_id_raises():
    world = WorldState()
    world.add_claim("F1", "first")
    with pytest.raises(ValueError, match="already exists"):
        world.add_claim("F1", "second")


def test_supersede_closes_old_version_and_opens_new_without_erasing_history():
    world = WorldState()
    world.add_claim("ADDRESS", "123 Old St", t_from=0.0, e_origin="move-in")

    assert world.holds("ADDRESS", 5.0)
    world.supersede("ADDRESS", "456 New Ave", t_from=10.0, e_origin="moved")

    # Old version still true before the supersession time -- not erased.
    assert world.holds("ADDRESS", 9.0)
    # New version true from the supersession time on.
    assert world.holds("ADDRESS", 10.0)

    history = world.history("ADDRESS")
    assert len(history) == 2
    old, new = history
    assert old.t_from == 0.0 and old.t_to == 10.0
    assert new.t_from == 10.0 and new.t_to is None
    # The claim's own human-readable content reflects the latest version.
    assert world.claims["ADDRESS"].content == "456 New Ave"


def test_supersede_can_retract_by_flipping_polarity():
    world = WorldState()
    world.add_claim("F1", "the audit found an issue", t_from=0.0, e_origin="report")
    world.supersede("F1", "the audit finding was retracted", polarity=False, t_from=20.0, e_origin="retraction")
    assert world.holds("F1", 10.0)
    assert not world.holds("F1", 20.0)


def test_supersede_without_an_existing_claim_raises():
    world = WorldState()
    with pytest.raises(ValueError, match="no open fluent version"):
        world.supersede("NOPE", "new content", t_from=1.0, e_origin="e1")
