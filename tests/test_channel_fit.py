"""Diagnostic channel-fit switches (exp11; retired from every engine version): what they do, and that v10
is untouched."""
from __future__ import annotations

import pytest

from simulator.engine.life import BEHAVIOR_DIAGNOSTIC, BEHAVIOR_V10

DIAG = BEHAVIOR_V10 + BEHAVIOR_DIAGNOSTIC
from simulator.scenario.calibration import apply_calibration
from simulator.scenario.loader import build, load_spec
from simulator.society import conduct as SC

GUL = "simulator/scenario/scenarios/gulfstar_2026_staffed.yaml"
ACA = "simulator/scenario/scenarios/academic_va_2026_staffed.yaml"


def calibrated(path=GUL, behavior=DIAG, seed=1000):
    spec = load_spec(path)
    spec["calibration"] = {**(spec.get("calibration") or {}), "profile": "enron_v6", "archetypes": "sampled"}
    spec["generation"] = {**(spec.get("generation") or {}), "behavior": sorted(behavior), "seed": seed}
    return apply_calibration(spec)


def run(path, behavior, days=6, seed=3):
    res = build(calibrated(path, behavior), seed=seed, days=days)
    res.sim.run(until=res.end)
    return res.sim


@pytest.fixture(scope="module", params=[GUL, ACA], ids=["gulfstar", "academia"])
def v11(request):
    return run(request.param, DIAG)


def test_capabilities():
    assert SC.feasible("email", {"verbal", "document", "group"})
    assert SC.feasible("direct", {"verbal"})
    assert not SC.feasible("direct", {"verbal", "document"})
    assert not SC.feasible("direct", {"verbal", "group"})


def test_no_offchannel_act_carries_a_document_or_a_group(v11):
    sim = v11
    direct = [a for a in sim.acts.values() if a.channel == "direct"]
    assert direct
    for a in direct:
        need = SC.requirements(sim, a.sender, a.recipients, a.intent, a.claims, a.forward_of)
        assert need <= SC.CAPABILITIES["direct"], (a.act_id, a.intent, sorted(need))
        assert len(a.recipients) <= SC.DIRECT_MAX_RECIPIENTS
        assert not any(getattr(cl := sim.world.claims.get(c), "kind", None) == "deliverable"
                       and cl.origin_agent == a.sender for c in a.claims) or a.intent in SC.REPORT_INTENTS
        if a.forward_of is not None and a.intent == "forward":
            assert sim.acts[a.forward_of].channel not in SC.WRITTEN_CHANNELS


def test_exclusions_happen_and_are_logged(v11):
    log = getattr(v11, "channel_fit_log", {})
    assert sum(log.values()) > 0
    assert all(k.split("|")[1] in ("route_excluded", "direct->email") for k in log)


def test_a_verbal_relay_and_a_handoff_may_stay_offchannel(v11):
    sim = v11
    parent = next(a for a in sim.acts.values() if a.channel == "direct")
    x, y = parent.recipients[0], parent.sender
    assert SC.requirements(sim, x, [y], "forward", (), parent.act_id) == {"verbal"}
    email_parent = next(a for a in sim.acts.values() if a.channel == "email")
    assert "document" in SC.requirements(sim, x, [y], "forward", (), email_parent.act_id)
    assert SC.requirements(sim, x, [y], "handoff", (), email_parent.act_id) == {"verbal"}


def test_epistemic_semantics_hold(v11):
    sim = v11
    assert sim.uar_report()["unsupported"] == 0
    for a in [a for a in sim.acts.values() if a.channel == "direct"][:300]:
        for r, rec in a.receptions.items():
            for c in rec.understood:
                if c in sim.world.claims:
                    assert sim.ledger.provenance(r, c) is not None
    # an act moved to email is delivered and read like any email
    moved = [a for a in sim.acts.values() if a.channel == "email" and a.intent in ("deliver", "answer")
             and a.in_reply_to and sim.acts.get(a.in_reply_to) is not None
             and sim.acts[a.in_reply_to].channel == "direct"]
    for a in moved[:100]:
        assert a.message_id is not None and a.receptions


def test_neutral_preference_at_default_urgency_and_no_policy():
    assert SC.CHANNEL_POLICY == {}
    assert SC.PROX_SAME_DEPT > 1.0 > SC.PROX_OTHER_ORG


def test_v10_has_no_channel_fit():
    sim = run(GUL, BEHAVIOR_V10, days=3)
    assert not getattr(sim, "channel_fit_log", None)
    assert "channel_fit" not in sim.behavior and "channel_pref" not in sim.behavior


def test_a_status_line_may_be_said_but_a_deliverable_is_handed_over(v11):
    sim = v11
    su = [a for a in sim.acts.values() if a.intent == "status_update"]
    dl = [a for a in sim.acts.values() if a.intent == "deliver"]
    assert su and dl
    for a in su:  # a status line never needs a document channel (a large audience still needs a group one)
        assert "document" not in SC.requirements(sim, a.sender, a.recipients, a.intent, a.claims, a.forward_of)
    b = dl[0]
    assert "document" in SC.requirements(sim, b.sender, b.to, b.intent, b.claims, b.forward_of)
