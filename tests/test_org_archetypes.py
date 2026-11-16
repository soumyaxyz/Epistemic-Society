"""Organization archetypes: seeded per-organization draws applied to people."""

import numpy as np
import pytest

from simulator.scenario import org_archetypes as OA


def test_draws_are_seeded_and_differ_by_org():
    a = OA.draw("bank", "0:org:x")
    assert a == OA.draw("bank", "0:org:x")
    assert a != OA.draw("bank", "0:org:y")
    assert a != OA.draw("bank", "1:org:x")


def test_spread_shrinks_with_scale():
    c = OA.ARCHETYPES["consultancy"]["centre"]
    far = [abs(np.log(OA.draw("consultancy", f"k{i}")["external"] / c["external"])) for i in range(300)]
    near = [abs(np.log(OA.draw("consultancy", f"k{i}", 0.2)["external"] / c["external"])) for i in range(300)]
    assert np.mean(near) < 0.4 * np.mean(far)


def test_archetype_of():
    assert OA.archetype_of({"archetype": "law_firm"}) == "law_firm"
    assert OA.archetype_of({"kind": "regulator", "name": "X"}) == "government"
    assert OA.archetype_of({"name": "Lakeshore Bank"}) == "bank"
    assert OA.archetype_of({"name": "Zzz"}) == "default"
    with pytest.raises(ValueError):
        OA.archetype_of({"id": "o", "archetype": "nope"})


def test_reshape_week_keeps_total_and_moves_weekend():
    r = np.ones((7, 24))
    s = dict(start_h=1.5, offhours=1.0, weekend=2.0)
    out = OA.reshape_week(r, s)
    assert out.sum() == pytest.approx(r.sum())
    assert out[5:].mean() > out[:5].mean()


def test_tilt():
    assert OA.tilt([0.5, 0.5], 0.0) == [0.5, 0.5]
    up = OA.tilt([0.5, 0.3, 0.2], 0.5)
    assert sum(up) == pytest.approx(1.0) and up[2] > 0.2


def test_apply_changes_people_by_org():
    spec = {"organizations": [{"id": "a", "archetype": "tech_software"}, {"id": "b", "archetype": "government"}]}
    humans = [{"id": f"{o}{i}", "org": o, "traits": {"initiation_rate": 1.0, "cc_rate": 0.2, "responsiveness": 1.0},
               "weekly_rates": np.ones((7, 24)).tolist(),
               "relationships": [{"to": f"{'b' if o == 'a' else 'a'}0", "type": "client", "weight": 0.4}]}
              for o in "ab" for i in range(30)]
    rec = OA.apply(spec, humans, [], seed=7)
    assert rec["organizations"]["a"]["archetype"] == "tech_software"
    vol = {o: np.mean([h["traits"]["initiation_rate"] for h in humans if h["org"] == o]) for o in "ab"}
    assert vol["a"] != vol["b"]
    wk = {o: np.mean([np.asarray(h["weekly_rates"])[5:].mean() for h in humans if h["org"] == o]) for o in "ab"}
    assert wk["a"] > wk["b"]  # tech works more weekends than government
    ext = [h["relationships"][0]["weight"] for h in humans]
    assert any(w != 0.4 for w in ext)


def test_lofi_archetype_shapes_low_fidelity_rhythm_and_recipients():
    """behavior lofi_archetype: a low-fidelity person's weekly shape, Cc share and recipient counts follow the
    organization's archetype around the shared profile (before, every world had the one shared rhythm)."""
    import numpy as np
    from simulator.scenario import org_archetypes as OA
    shape = [[1.0 if d < 5 and 8 <= h < 18 else 0.2 for h in range(24)] for d in range(7)]
    shared = {"weekly_shape": shape, "cc_share": 0.1, "n_to_dist": [0.7, 0.2, 0.1], "n_cc_dist": [0.8, 0.2]}
    spec = {"organizations": [{"id": "h", "name": "Bayou City Hospital"}, {"id": "e", "name": "Acme Energy Trading"}]}
    lofi = [{"id": f"{o}{i}", "org": o, "reactive": {"initiation_per_month": 1.0}} for o in "he" for i in range(30)]
    OA.apply(spec, [], lofi, seed=1, lofi_shared=shared)

    def weekend(o):
        return np.mean([np.asarray(a["reactive"]["weekly_shape"])[5:].sum() / np.asarray(a["reactive"]["weekly_shape"]).sum()
                        for a in lofi if a["org"] == o])
    assert weekend("h") > weekend("e")
    assert all(abs(np.asarray(a["reactive"]["weekly_shape"]).mean() - np.asarray(shape).mean()) < 1e-3 for a in lofi)
    assert all("cc_share" in a["reactive"] and len(a["reactive"]["n_to_dist"]) == 3 for a in lofi)
    # without the switch the low-fidelity person keeps the shared profile
    lofi2 = [{"id": "x", "org": "h", "reactive": {"initiation_per_month": 1.0}}]
    OA.apply(spec, [], lofi2, seed=1)
    assert "weekly_shape" not in lofi2[0]["reactive"]


def test_lofi_reactive_wins_over_shared_profile_only_with_switch():
    from simulator.engine.lofi import LofiParams
    shared, own = {"cc_share": 0.1}, {"cc_share": 0.3}
    assert LofiParams.from_layers({}, own, shared, {}).cc_share == 0.1  # v6 order: shared profile wins
    assert LofiParams.from_layers({}, shared, own, {}).cc_share == 0.3  # lofi_archetype order: the person's own


def test_archetype_threads_reach_forwarding_fatigue_and_recipient_spread():
    """behavior archetype_threads: forward, continuation and recipients also move the thread knobs they describe
    (forward_propensity, fatigue, recipient_beta); without the switch those knobs keep the fitted profile values."""
    import copy
    from simulator.scenario import org_archetypes as OA
    traits = {"forward_propensity": 0.3, "fatigue": 0.85, "recipient_beta": 2.0, "forward_rate": 0.01}
    spec = {"organizations": [{"id": "u", "name": "Example University", "archetype": "university"}]}
    humans = [{"id": f"p{i}", "org": "u", "traits": dict(traits)} for i in range(40)]
    lofi = [{"id": f"l{i}", "org": "u", "reactive": {}} for i in range(10)]
    plain = copy.deepcopy(humans)
    OA.apply(spec, humans, lofi, seed=3, lofi_shared={"fatigue": 0.85}, threads=True)
    OA.apply(spec, plain, [], seed=3)
    rec = OA.apply(spec, [], [], seed=3)["organizations"]["u"]
    assert all(p["traits"][k] == traits[k] for p in plain for k in ("forward_propensity", "fatigue", "recipient_beta"))
    fwd = sum(p["traits"]["forward_propensity"] for p in humans) / len(humans)
    assert (fwd > 0.3) == (rec["forward"] > 1.0)
    assert all(0.05 <= p["traits"]["fatigue"] <= 0.99 for p in humans)
    assert all("fatigue" in a["reactive"] for a in lofi)
    assert OA.longer_chains(0.85, 2.0) == 0.925 and OA.longer_chains(0.85, 1.0) == 0.85


def test_behavior_v9_is_v8_plus_archetype_threads():
    from simulator.engine.life import BEHAVIOR_ALL, BEHAVIOR_V8, BEHAVIOR_V9
    assert BEHAVIOR_V9 == BEHAVIOR_V8 + ("archetype_threads",)
    assert set(BEHAVIOR_V9) <= set(BEHAVIOR_ALL)
