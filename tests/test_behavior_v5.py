"""Engine behavior switches (simulator/engine/life.py BEHAVIOR_V5)."""
import json
import math
from types import SimpleNamespace

import numpy as np
import yaml

from simulator.engine import life as L
from simulator.scenario import org_archetypes as OA

ACA = "simulator/scenario/scenarios/academic_va_2026_staffed.yaml"


def _rt(behavior, level=0.5, rate=2.0):
    """A bare runtime with a constant activity level, for the intent accounting only."""
    rt = L.AgentRuntime.__new__(L.AgentRuntime)
    rt.sim = SimpleNamespace(behavior=frozenset(behavior), calendar=SimpleNamespace(local=lambda t, tz: t))
    rt.activity = SimpleNamespace(level=lambda local: level, awake=lambda local: 1.0)  # awake throughout
    rt.p = SimpleNamespace(traits=SimpleNamespace(initiation_rate=rate), intent_mix={"status_update": 1.0},
                           schedule=SimpleNamespace(tz="UTC", unavailable_reason=lambda t: None), concerns=())
    rt.intents, rt.rng = [], __import__("random").Random(0)
    return rt


def test_exposure_splits_time_by_activity_level():
    rt = _rt(["intent_integrate"], level=0.25)
    w, o = rt._exposure(600.0, 10_000.0)
    assert math.isclose(w, 2.5) and math.isclose(o, 7.5)
    w, o = rt._exposure(30 * 1440.0, 1e6)  # capped at a week
    assert math.isclose(w + o, L.INTEGRATE_MAX_MIN / 60.0)


def test_intents_accrue_over_the_whole_gap_only_with_the_switch():
    n_old = n_new = 0
    for k in range(200):
        a, b = _rt([], level=1.0), _rt(["intent_integrate"], level=1.0)
        a.rng.seed(k), b.rng.seed(k)
        a._spawn_intents("working", 12 * 60.0, 1e5)
        b._spawn_intents("working", 12 * 60.0, 1e5)
        n_old, n_new = n_old + len(a.intents), n_new + len(b.intents)
    assert 5.0 < n_old / 200 < 7.0  # 3 h cap x rate 2
    assert 21.0 < n_new / 200 < 27.0  # 12 h x rate 2


def test_reply_cc_keeps_the_parents_other_recipients():
    ref = SimpleNamespace(sender="s", to=("me", "x"), cc=("y",))
    rt = _rt(["reply_cc"])
    rt.id, rt.p.traits.reply_all = "me", 1.0
    assert rt._reply_cc(ref) == ["x", "y"]
    rt.sim.behavior = frozenset()
    assert rt._reply_cc(ref) == []
    rt.sim.behavior, rt.p.traits.reply_all = frozenset(["reply_cc"]), 0.0
    assert rt._reply_cc(ref) == []


def test_activity_reshape_moves_the_acting_shape():
    spec = {"organizations": [{"id": "u", "archetype": "university"}]}

    def humans():
        return [{"id": f"p{i}", "org": "u", "traits": {}, "weekly_rates": np.ones((7, 24)).tolist(),
                 "activity": {"shape": np.ones(168).tolist()}} for i in range(5)]
    off, on = humans(), humans()
    OA.apply(spec, off, [], seed=3)
    OA.apply(spec, on, [], seed=3, reshape_activity=True)
    assert off[0]["activity"]["shape"] == np.ones(168).tolist()
    assert on[0]["activity"]["shape"] != off[0]["activity"]["shape"]
    assert math.isclose(sum(on[0]["activity"]["shape"]), 168.0, rel_tol=1e-4)


def test_generate_v5_records_behavior_and_draws_people_per_seed(tmp_path):
    from simulator.generate import main as gen
    rec = {}
    for s in (11, 12):
        out = tmp_path / f"s{s}"
        gen([ACA, "--seed", str(s), "--out", str(out), "--no-index", "--days", "2", "--calibration", "enron_v4",
             "--archetypes", "sampled", "--behavior", "v5,-reply_cc"])
        fz = yaml.safe_load((out / "scenario.frozen.yaml").read_text())
        assert fz["generation"]["behavior"] == sorted(set(L.BEHAVIOR_V5) - {"reply_cc"})
        assert fz["calibration"]["seed"] == s and fz["calibration"]["org_seed"] == s
        rec[s] = json.dumps(fz["calibration"]["org_settings"], sort_keys=True)
    assert rec[11] != rec[12]
