"""Engine v1.0 causal day (simulator/society/daylife.py): rhythm from sleep, work and habit."""
from __future__ import annotations

import numpy as np

from simulator.society import daylife as DL

# ATUS 2005-09 Table A-4, management, business and financial operations: % at work at the start of each hour
ATUS_MGMT = [2.0, 1.0, .7, .7, 1.6, 3.4, 8.2, 23.3, 51.8, 71.7, 75.2, 76.2, 54.6, 62.1, 72.4, 72.0, 64.2, 40.9, 21.4,
             12.5, 9.9, 8.7, 5.7, 3.9]


def _pop(n=600, year=2001, s=None):
    return [DL.draw(f"t:{i}", year, s) for i in range(n)]


def test_nobody_works_asleep():
    for d in _pop(200):
        act, chk = DL.shapes(d)
        for day in range(7):
            for hh in range(24):
                if all(not DL._awake(d, day, hh + (k + 0.5) / 4) for k in range(4)):
                    assert act[day, hh] <= DL.ASLEEP_LEVEL + 1e-9 and chk[day, hh] <= DL.ASLEEP_LEVEL + 1e-9


def test_the_alarm_precedes_work():
    for d in _pop(300):
        assert d["wake_w"] <= d["start"] - DL.MORNING_H + 1e-9


def test_weekday_work_follows_atus():
    """The generated population reproduces the independent ATUS working-day curve (not Enron)."""
    pop = _pop(1500)
    w = np.zeros(24)
    for d in pop:
        for hh in range(24):
            h = hh + 0.001
            at = d["start"] <= h < d["end"] and not (d["lunch"] <= h < d["lunch"] + DL.LUNCH_MIN / 60)
            if at:
                w[hh] += 1.0
            elif DL._awake(d, 2, h):  # an evening session (working-time style), any medium
                lo, hi = DL.evening_window(d, 2)
                if lo <= h < hi:
                    w[hh] += d["p_evening"] * min(DL.EVENING_H / max(hi - lo, DL.EVENING_H), 1.0)
    w /= len(pop)
    ref = np.array(ATUS_MGMT) / max(ATUS_MGMT)
    assert np.max(np.abs(w[6:22] - ref[6:22])) < 0.12, np.round(w - ref, 2)


def test_organization_settings_enter_the_day():
    base = np.mean([d["start"] for d in _pop(400)])
    late = np.mean([d["start"] for d in _pop(400, s={"start_h": 1.0})])
    assert 0.8 < late - base < 1.2
    pw = np.mean([DL.p_weekend(d) for d in _pop(400)])
    pw2 = np.mean([DL.p_weekend(d) for d in _pop(400, s={"weekend": 1.5})])
    assert pw2 > pw


def test_after_hours_checking_grows_with_the_era():
    def evening(year):
        return np.mean([DL.shapes(d)[1][:5, 20:23].mean() for d in _pop(300, year)])
    assert evening(2026) > evening(2001)


def test_low_fidelity_shape_has_mean_one():
    ws = np.asarray(DL.send_shape(DL.draw("x", 2001)))
    assert ws.shape == (7, 24) and abs(ws.mean() - 1.0) < 1e-3
