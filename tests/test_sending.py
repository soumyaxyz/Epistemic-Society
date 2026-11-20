"""Engine v1.0 email timing (simulator/society/sending.py): decided, composed and sent times."""
from __future__ import annotations

import pytest

from simulator.engine.life import BEHAVIOR_V11, BEHAVIOR_V12
from simulator.scenario.calibration import apply_calibration
from simulator.scenario.loader import build, load_spec
from simulator.society import sending as SD

ACADEMIA = "simulator/scenario/scenarios/academic_va_2026_staffed.yaml"


def _run(behavior, adoption=None, days=14):
    spec = load_spec(ACADEMIA)
    spec["calibration"] = {**(spec.get("calibration") or {}), "profile": "enron_v6", "archetypes": "sampled"}
    spec["generation"] = {**(spec.get("generation") or {}), "behavior": sorted(behavior), "seed": 1000}
    if adoption is not None:
        spec["setting"] = {**(spec.get("setting") or {}), "send_later_adoption": adoption}
    res = build(apply_calibration(spec), seed=11, days=days)
    res.sim.run(until=res.end, plan_from=0.0)
    return res.sim


@pytest.fixture(scope="module")
def held():
    return _run(BEHAVIOR_V12, adoption=1.0)  # everyone a scheduler: every path exercised


def _human_email(sim):
    return [a for a in sim.acts.values() if a.channel == "email" and a.message_id
            and sim.actor_types.get(a.sender, "human") == "human" and a.sender not in sim.lists]


def test_three_times_are_ordered(held):
    acts = _human_email(held)
    assert acts
    for a in acts:
        assert a.decided_at is not None and a.composed_at is not None
        assert a.decided_at <= a.composed_at + 1e-6 <= a.t + 2e-6, (a.act_id, a.decided_at, a.composed_at, a.t)
        assert held.messages[a.message_id].date == a.t


def test_held_mail_is_written_off_hours_and_sent_at_work(held):
    late = [a for a in _human_email(held) if a.t > a.composed_at + 1e-6]
    assert late, "no email was held"
    for a in late:
        assert SD._mode(held, a.sender, a.composed_at) != "working"
        assert SD._mode(held, a.sender, a.t) == "working"
        assert a.category not in SD.NOT_HELD_CATEGORIES and a.importance < SD.URGENT
        for r in a.receptions.values():
            assert r.t_received is None or r.t_received >= a.t


def test_decisions_precede_composition(held):
    """Intents and commitments are decided before the check-in that writes them."""
    acts = _human_email(held)
    assert sum(1 for a in acts if a.composed_at - a.decided_at > 1.0) > 0.05 * len(acts)


def test_automated_mail_is_never_held(held):
    for a in held.acts.values():
        if a.channel == "email" and held.actor_types.get(a.sender) == "automated" and a.composed_at is not None:
            assert a.t == a.composed_at


def test_drafts_leave_no_open_marks(held):
    for agent in held.runtimes:
        for c in held.commitments.C(agent, held.env.now):
            if c.data.get("drafted"):
                assert c.data["drafted"] in held.outbox


def test_no_adoption_means_sent_when_written():
    sim = _run(BEHAVIOR_V12, adoption=0.0, days=7)
    acts = _human_email(sim)
    assert acts and all(a.t == a.composed_at for a in acts)


def test_without_outbox_behavior_nothing_is_held():
    sim = _run(BEHAVIOR_V11, days=7)
    assert not sim.outbox
    assert all(a.t == a.composed_at for a in _human_email(sim))


def test_adoption_is_an_era_and_organization_tendency():
    assert SD.adoption(2001) < SD.adoption(2026)
    assert SD.adoption(1998) == SD.adoption(2001) and SD.adoption(2030) == SD.adoption(2026)
    assert SD.ORG_NORM["university"] > 1.0 > SD.ORG_NORM["energy_trading"]
