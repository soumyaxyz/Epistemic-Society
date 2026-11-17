"""Calibration overlay, es_v1 decision features and structural statistics.

Synthetic profile and tables only: no corpus data is needed."""

from __future__ import annotations

import math

from simulator.evaluation import structural as S
from simulator.scenario.calibration import apply_calibration
from simulator.scenario.loader import build, load_spec
from simulator.slots.decision import DecisionState, StatisticalDecision, features_es_v1, fit_weights

SCEN = "simulator/scenario/scenarios/gulfstar_2026_staffed.yaml"


def _block(shape_peak: int, vol: list[float], resp: float = 1.0) -> dict:
    rates = [[1.0 if 8 <= h < 18 and d < 5 else 0.1 for h in range(24)] for d in range(7)]
    rates[0][shape_peak] = 3.0
    return {"weekly_rates": rates, "n_to_dist": [0.7, 0.2, 0.1], "n_cc_dist": [0.8, 0.2], "cc_rate": 0.2,
            "question_share_new": 0.2, "responsiveness_rel": resp,
            "volume_per_window": {"sorted": sorted(vol), "p50": sorted(vol)[len(vol) // 2]}}


def profile() -> dict:
    dec = {"source": "test", "feature_set": "es_v1", "gate_obligations": True, "intercept": -2.0,
           "weights": {"q": 1.0, "is_to": 0.5}}
    pooled = _block(9, [0.5, 1.0, 2.0, 4.0, 8.0])
    pooled.update({"decision": dec, "reply_all": 0.5})
    return {"name": "test", "version": 1, "pooled": pooled,
            "archetypes": {"a1": {**_block(10, [0.5, 1.0], 0.8), "share": 0.5},
                           "a2": {**_block(11, [4.0, 8.0], 1.2), "share": 0.5}},
            "archetype_model": {"decision": {**dec, "weights": {"q": 1.0, "ra=a2": 0.4}}},
            "moments": {"volume_scale": 0.2, "responsiveness": 0.7, "intercept_shift": -0.1},
            "moments_arch": {"volume_scale": 0.25, "responsiveness": 0.6, "intercept_shift": 0.1},
            "targets": {}}


def _humans(spec):
    from simulator.scenario.schema import all_agent_entries
    return [a for a, g in all_agent_entries(spec)
            if (g or {}).get("kind") not in ("automated", "list") and (g or {}).get("fidelity") != "low"]


def test_overlay_sets_calibrated_fields_and_keeps_rank():
    spec = load_spec(SCEN)
    spec["calibration"] = {"profile": "test", "lofi_profile": "enron_v6_lofi", "archetypes": "off", "org_archetypes": "off"}
    hand = {a["id"]: (a.get("traits") or {}).get("initiation_rate", 0.45) for a in _humans(spec)}
    out = apply_calibration(spec, profile())
    hum = _humans(out)
    assert all(len(a["weekly_rates"]) == 7 and len(a["weekly_rates"][0]) == 24 for a in hum)
    assert all(a["traits"]["n_to_dist"] == [0.7, 0.2, 0.1] for a in hum)
    assert all(abs(sum(a["intent_mix"][k] for k in ("routine_request", "question", "chat_ping", "schedule_meeting"))
                   - 0.2) < 1e-3 for a in hum)
    # rank-preserving volume map: a higher hand-set initiation rate never maps lower
    pairs = sorted((hand[a["id"]], a["traits"]["initiation_rate"]) for a in hum)
    assert all(x[1] <= y[1] for x, y in zip(pairs, pairs[1:]) if x[0] < y[0])
    assert out["generation"]["decision"]["weights"]["intercept_shift"] == -0.1
    assert out["calibration"]["applied"]


def test_org_archetypes_perturb_the_overlay_by_organization():
    spec = load_spec(SCEN)
    spec["calibration"] = {"profile": "test", "lofi_profile": "enron_v6_lofi", "archetypes": "off"}
    out = apply_calibration(spec, profile())
    hum = _humans(out)
    assert out["calibration"]["org_settings"]["organizations"]
    assert any(a["traits"]["n_to_dist"] != [0.7, 0.2, 0.1] for a in hum)
    again = apply_calibration(spec, profile())
    assert [a["traits"] for a in _humans(again)] == [a["traits"] for a in hum]  # seeded by the world seed


def test_archetypes_sampled_and_explicit():
    spec = load_spec(SCEN)
    hum = _humans(spec)
    hum[0]["archetype"] = "a2"
    spec["calibration"] = {"profile": "test", "lofi_profile": "enron_v6_lofi", "archetypes": "sampled", "seed": 3}
    out = apply_calibration(spec, profile())
    arch = {a["id"]: a.get("archetype") for a in _humans(out)}
    assert arch[hum[0]["id"]] == "a2"
    assert set(arch.values()) <= {"a1", "a2"}
    assert out["generation"]["decision"]["weights"]["weights"].get("ra=a2") == 0.4
    again = apply_calibration(spec, profile())
    assert {a["id"]: a.get("archetype") for a in _humans(again)} == arch  # assignment is a scenario property


def test_calibrated_build_runs_and_gates_replies(monkeypatch):
    import simulator.scenario.calibration as cal
    real = cal.load_profile
    monkeypatch.setattr(cal, "load_profile", lambda ref: real(ref) if str(ref).endswith("_lofi") else profile())
    spec = load_spec(SCEN)
    spec["calibration"] = {"profile": "test", "lofi_profile": "enron_v6_lofi", "archetypes": "sampled"}
    res = build(spec, seed=1, days=4)
    rt = next(iter(res.sim.runtimes.values()))
    assert getattr(rt.decision, "gate", False)
    assert any(r.p.weekly_rates is not None for r in res.sim.runtimes.values())
    res.sim.run(until=res.end)
    outcomes = {c.outcome for c in res.sim.commitments.all()}
    assert "unanswered" in outcomes or "done" in outcomes


def _state(**kw) -> DecisionState:
    base = dict(agent_id="x", role="r", archetype="a2", item_kind="mail", speech_act="question", sender="y",
                sender_role="r", n_recipients=2, is_to=True, status="new", hour=9, weekday=1, mode="working",
                priority=0.5, importance=0.4, relevance=0.5, urgency=0.0, tie=0.6, prior_a_to_b=3, prior_b_to_a=0)
    base.update(kw)
    return DecisionState(**base)


def test_es_v1_features_and_statistical_decision():
    f = features_es_v1(_state())
    assert f["q"] == 1.0 and f["is_to"] == 1.0 and f["ra=a2"] == 1.0 and f["never_ba"] == 1.0
    assert math.isclose(f["log_nrec"], math.log(2))
    d = StatisticalDecision({"feature_set": "es_v1", "intercept": 0.0, "intercept_shift": -1.0, "weights": {"q": 1.0},
                             "gate_obligations": True})
    assert d.gate and math.isclose(d.p_reply(_state()), 0.5)
    assert d.respond(_state(speech_act="answer")).action == "reply"  # replies to replies are scored, not ignored


def test_fit_weights_feature_fn():
    rows = [{"x": i % 2, "replied": bool(i % 2)} for i in range(40)]
    w = fit_weights(rows, feature_fn=lambda r: {"q": float(r["x"])})
    assert w["weights"]["q"] > 0


def _row(i, sender, to, t, thread, status="new", cust=True):
    return {"id": str(i), "sender": sender, "to": to, "cc": [], "t": t, "hour": 10, "weekday": 1, "thread": thread,
            "status": status, "n_words": 10, "custodian": cust, "run": ""}


def test_reply_pairs_rule_and_graph():
    rows = [_row(1, "a", ["b"], 0, "t1"), _row(2, "b", ["a"], 3600, "t1", "reply"),
            _row(3, "a", ["c"], 10, "t2"), _row(4, "c", ["a"], 9 * 86400, "t2", "reply")]
    t = S.Table(rows, {"a", "b", "c"})
    rp = S.reply_pairs(t)
    assert rp["n"] == 4 and math.isclose(rp["rate"], 0.25) and math.isclose(rp["latency_h"][0], 1.0)
    assert S.thread_lengths(t) == [2, 2]
    assert S.volume(t) == [2, 1, 1]


def test_discriminator_separates_shifted_features():
    import numpy as np
    rng = np.random.default_rng(0)
    res = S.two_sample(rng.normal(0, 1, (60, 3)), rng.normal(2, 1, (60, 3)), n_boot=50)
    assert res["auroc"] > 0.9 and 0 < res["delta"] <= 1
