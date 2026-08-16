"""Tests for the Phase 3 step 2 scaled scenario (simulator/scenarios/small_org.py)."""

from __future__ import annotations

from simulator.evaluation.grounding_checker import check_grounding
from simulator.scenarios.small_org import (
    HELIOS_AGENTS,
    NIMBUS_AGENTS,
    build_scenario,
)


def run():
    world, ledger, scheduler = build_scenario()
    scheduler.run(until=200)
    return world, ledger


def test_scale():
    world, _ledger = run()
    assert len(world.agent_ids) == 14
    assert len(world.claims) == 15
    assert world.agent_ids == HELIOS_AGENTS | NIMBUS_AGENTS


def test_zero_leakage_at_scale():
    world, ledger = run()
    report = check_grounding(world, ledger)
    assert report.total_claims > 0
    assert report.is_fully_grounded
    assert report.epistemic_leakage_rate == 0.0


def test_cross_org_isolation():
    """The sharing graph only has one one-way edge (ben_sr -> hana_sr), so no
    Nimbus-originated fact should ever reach a Helios agent."""
    _world, ledger = run()
    nimbus_facts = [f"F{i}" for i in range(9, 16)]
    for agent in HELIOS_AGENTS:
        for fact_id in nimbus_facts:
            assert not ledger.knows(agent, fact_id, 200.0), (
                f"{agent} should never know {fact_id} (Nimbus-originated, "
                "no path back to Helios)"
            )


def test_one_way_cross_org_channel_actually_moves_information():
    """The scenario is only interesting if the one-way edge actually does
    something — hana_sr should end up knowing at least one Helios fact via
    ben_sr, even though nothing flows back."""
    _world, ledger = run()
    helios_facts = [f"F{i}" for i in range(1, 9)]
    hana_knows = [f for f in helios_facts if ledger.knows("hana_sr", f, 200.0)]
    assert hana_knows, "hana_sr should have learned at least one Helios fact via ben_sr"


def test_pis_absorb_and_never_forward():
    """alice_pi and gus_pi have empty shares_with — they should never appear
    as the sender of an EMAIL_SENT event."""
    world, _ledger = run()
    senders = {e.actors[0] for e in world.event_log if e.event_type == "EMAIL_SENT" and e.actors}
    assert "alice_pi" not in senders
    assert "gus_pi" not in senders
