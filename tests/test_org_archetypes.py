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
