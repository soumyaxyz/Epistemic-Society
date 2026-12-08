"""Engine v1.0 working time (behavior `working_time`): awake, access and willing to work are separate states.

Working-time style and checking habit (society/daylife.py), shift staff around their shifts (institutions/rota.py),
on-call duty as an institutional assignment (institutions/oncall.py), off-duty reading as acquisition (life.py)."""
from __future__ import annotations

import numpy as np
import pytest

from simulator.engine import life as L
from simulator.engine.life import BEHAVIOR_V12
from simulator.institutions import oncall as OC
from simulator.scenario.calibration import apply_calibration
from simulator.scenario.loader import build, load_spec
from simulator.society import daylife as DL

GULFSTAR = "simulator/scenario/scenarios/gulfstar_2026_staffed.yaml"


def test_a_conventional_worker_does_not_work_off_schedule():
    """Outside the working day (and without a drawn weekend day) the level is nil: pending work waits."""
    for i in range(300):
        d = DL.draw(f"c:{i}", 2001)
        if d["style"]:
            continue
        assert d["p_evening"] == 0 and d["p_home"] == 0
        act, _ = DL.shapes(d, block=False)
        for day in range(7):
            for hh in range(24):
                if day >= 5 or hh + 1 <= d["start"] or hh >= d["end"]:
                    assert act[day, hh] <= DL.ASLEEP_LEVEL + 1e-9


def test_style_shares_follow_bls_and_the_organization():
    pop = [DL.draw(f"s:{i}", 2001) for i in range(4000)]
    sh = np.bincount([d["style"] for d in pop], minlength=3) / len(pop)
    assert np.max(np.abs(sh - np.array(DL.STYLE_MIX))) < 0.025, sh
    more = np.mean([DL.draw(f"s:{i}", 2001, {"offhours": 2.0})["style"] > 0 for i in range(2000)])
    assert more > 1.5 * (1 - DL.STYLE_MIX[0])


def test_checking_is_access_not_work():
    """Frequent checkers look at mail off work far more than they work off work."""
    d = next(d for d in (DL.draw(f"h:{i}", 2001) for i in range(500)) if d["habit"] == 0 and d["style"] == 0)
    act, chk = DL.shapes(d, block=False)
    eve = slice(20, 22)
    assert chk[:5, eve].mean() > 10 * max(act[:5, eve].mean(), 1e-6)


@pytest.fixture(scope="module")
def gulf():
    seen = []
    acq = L.AgentRuntime._acquire

    def _acquire(self, t, mail):
        seen.append((self.id, t, [i.ref.message_id for i in mail]))
        return acq(self, t, mail)

    L.AgentRuntime._acquire = _acquire
    try:
        spec = load_spec(GULFSTAR)
        spec["calibration"] = {**(spec.get("calibration") or {}), "profile": "enron_v6", "archetypes": "sampled"}
        spec["generation"] = {**(spec.get("generation") or {}), "behavior": sorted(BEHAVIOR_V12), "seed": 1000}
        res = build(apply_calibration(spec), seed=11, days=14)
        res.sim.run(until=res.end, plan_from=0.0)
    finally:
        L.AgentRuntime._acquire = acq
    return res.sim, seen


def test_people_work_only_in_sessions(gulf):
    sim, _ = gulf
    n = 0
    for rt in sim.runtimes.values():
        if rt.activity is None:
            continue
        for t, mode, _ in rt.checkins:
            if mode == "working":
                n += 1
                assert rt.session(t) is not None, (rt.id, t)
    assert n > 0


def test_shift_staff_work_mail_around_their_shifts(gulf):
    sim, _ = gulf
    staff = [rt for rt in sim.runtimes.values() if rt.activity is not None and rt.shifts()]
    if not staff:
        pytest.skip("no tracked shift staff in this world")
    for rt in staff:
        for t, mode, _ in rt.checkins:
            if mode == "working":
                assert any(a - L.SHIFT_MAIL_BEFORE_MIN <= t < a or b <= t < b + L.SHIFT_MAIL_AFTER_MIN
                           for a, b in rt.shifts())


def test_on_call_is_an_institutional_assignment(gulf):
    sim, _ = gulf
    reg = sim.__dict__.get("oncall") or {}
    assert reg, "no on-call duty installed"
    for a, periods in reg.items():
        assert sim.profiles[a].department
        for s, e, did, duty in periods:
            assert e > s and duty["remit"].get("categories")
    steps = [r for r in sim.__dict__.get("process_log", []) if r.get("step") == "oncall_period"]
    assert steps
    # one holder per duty at any time
    t = sim.warmup_end + 3 * 1440
    holders = {}
    for a, periods in reg.items():
        for s, e, did, _ in periods:
            if s <= t < e:
                holders.setdefault(did, []).append(a)
    assert holders and all(len(v) == 1 for v in holders.values())


def test_reading_off_duty_does_not_oblige_a_response_then(gulf):
    """Mail read off duty is acquired; answers to it come at work, unless urgent or the on-call remit."""
    sim, seen = gulf
    read = {(a, m): t for a, t, ms in seen for m in ms}
    assert read, "nobody read mail off duty"
    replies = [x for x in sim.acts.values() if x.channel == "email" and x.in_reply_to
               and (x.sender, x.in_reply_to) in read]
    off = [x for x in replies if sim.runtimes[x.sender].session(x.composed_at) is None]
    assert len(off) <= 0.2 * max(len(replies), 1), (len(off), len(replies))
