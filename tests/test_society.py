"""The society layer (simulator/society, engine v10): every actor a role x style at any fidelity."""

import collections
import copy
import math

import numpy as np
import pytest

from simulator.engine.life import BEHAVIOR_V10
from simulator.scenario.calibration import apply_calibration
from simulator.scenario.loader import build, fidelity_of, load_spec
from simulator.scenario.schema import all_agent_entries
from simulator.society import conduct as SC
from simulator.society import roles as R
from simulator.society import styles as S

GUL = "simulator/scenario/scenarios/gulfstar_2026.yaml"
MER = "simulator/scenario/scenarios/meridian_2001.yaml"


def calibrated(path=GUL, behavior=BEHAVIOR_V10, override=None, seed=1000):
    spec = load_spec(path)
    spec["calibration"] = {**(spec.get("calibration") or {}), "profile": "enron_v6", "archetypes": "sampled"}
    if override:
        spec["calibration"]["society_override"] = override
    spec["generation"] = {**(spec.get("generation") or {}), "behavior": sorted(behavior), "seed": seed}
    return apply_calibration(spec)


@pytest.fixture(scope="module")
def gul():
    return calibrated()


def people(spec):
    return [(a, g) for a, g in all_agent_entries(spec) if fidelity_of(a, g) in ("high", "low")]


# ------------------------------------------------------------------ 1. every actor is specified
def test_every_actor_has_a_role_and_a_style_at_any_fidelity(gul):
    ps = people(gul)
    assert ps
    for a, g in ps:
        soc = a.get("society")
        assert soc and soc["role"]["context"] and soc["style"] in S.STYLES, a["id"]
        assert set(soc["style_draw"]) == set(S.DIMS) and soc.get("settings"), a["id"]
    fam = [a for a, g in ps if a["society"]["relation"] is not None]
    low = [a for a, g in ps if fidelity_of(a, g) == "low"]
    assert fam and low and all(a["society"]["role"]["family"] for a in fam)
    # a low-fidelity person also carries the full-agent realization (promotion keeps the person)
    assert all(a.get("traits", {}).get("initiation_rate") is not None for a in low)


def test_family_members_have_their_own_lives(gul):
    fam = [a for a, _ in people(gul) if a["society"]["relation"] is not None]
    fams = collections.Counter(a["society"]["role"]["family"] for a in fam)
    ctx = collections.Counter(a["society"]["role"]["context"] for a in fam)
    assert len(fams) >= 4, fams  # employed, retirees, students, homemakers ... not one kind
    assert ctx["hospital"] < len(fam) / 2, ctx  # relatives of physicians are not hospital staff by default
    spouses = [a for a in fam if a["society"]["relation"] == "spouse"]
    assert spouses and any(a["society"]["role"]["context"] != "hospital" for a in spouses)
    assert all(a["society"]["anchor"] for a in fam)


def test_styles_vary_inside_one_organization(gul):
    staff = [a for a, _ in people(gul) if a.get("org") == "bayou"]
    assert len({a["society"]["style"] for a in staff}) >= 6
    vols = [a["society"]["settings"]["volume"] for a in staff]
    assert np.std(np.log(vols)) > 0.3  # people of one organization do not behave alike


def test_style_normalization_keeps_fitted_email_moments():
    tot = sum(v["prevalence"] for v in S.STYLES.values())
    for d in ("volume", "reply"):
        m = sum(v["prevalence"] * math.log(v["centre"][d] / S.NORM[d] * (1 - v["centre"]["offchannel"]))
                for v in S.STYLES.values()) / tot
        assert abs(m) < 1e-9
    assert abs(sum(v["prevalence"] * (v["centre"]["recipients"] - S.NORM["recipients"])
                   for v in S.STYLES.values()) / tot) < 1e-9


def test_every_style_can_answer():
    for name, v in S.STYLES.items():  # a complete repertoire: nobody is unable to respond
        c = v["centre"]
        assert c["reply"] > 0 and c["volume"] > 0, name
        assert c["offchannel"] < 1.0, name


# ------------------------------------------------------------------ 2. interventions
def _week(a):
    return np.asarray(a["reactive"]["weekly_shape"], float)


def test_role_intervention_moves_rhythm_not_style():
    base = calibrated(override=[{"select": {"kind": "family"}, "role": "education",
                                 "style": "steady"}])
    home = calibrated(override=[{"select": {"kind": "family"}, "role": "school_student", "style": "steady"}])
    fb = {a["id"]: a for a, _ in people(base) if a["society"]["relation"] is not None}
    fh = {a["id"]: a for a, _ in people(home) if a["society"]["relation"] is not None}
    ids = sorted(fb)
    wk = lambda w: w[5:].sum() / w.sum()
    off = lambda w: (w[:5, :8].sum() + w[:5, 18:].sum()) / w[:5].sum()
    assert np.mean([off(_week(fh[i])) for i in ids]) > np.mean([off(_week(fb[i])) for i in ids]) + 0.05
    assert np.mean([wk(_week(fh[i])) for i in ids]) > np.mean([wk(_week(fb[i])) for i in ids])
    assert all(fb[i]["society"]["style_draw"] == fh[i]["society"]["style_draw"] for i in ids)


def test_style_intervention_moves_volume_and_channel_not_role():
    lo = calibrated(override=[{"select": {"kind": "family"}, "style": "minimal_offchannel"}])
    hi = calibrated(override=[{"select": {"kind": "family"}, "style": "heavy_hub"}])
    fl = {a["id"]: a for a, _ in people(lo) if a["society"]["relation"] is not None}
    fh = {a["id"]: a for a, _ in people(hi) if a["society"]["relation"] is not None}
    ids = sorted(fl)
    assert all(fl[i]["society"]["role"] == fh[i]["society"]["role"] for i in ids)
    v = lambda d, i: d[i]["society"]["settings"]["volume"]
    assert np.median([v(fh, i) / v(fl, i) for i in ids]) > 3
    assert np.mean([fl[i]["society"]["style_draw"]["offchannel"] for i in ids]) > \
        np.mean([fh[i]["society"]["style_draw"]["offchannel"] for i in ids]) + 0.3


def _family_channels(spec, days=6):
    res = build(spec, seed=1, days=days)
    res.sim.run(until=res.end)
    fam = {a["id"] for a, _ in people(spec) if a["society"]["relation"] is not None}
    ch = collections.Counter(act.channel for act in res.sim.acts.values() if act.sender in fam)
    return ch, res


def test_offchannel_style_moves_family_mail_off_email():
    on, _ = _family_channels(calibrated(override=[{"select": {"kind": "family"}, "style": "offchannel_responder"}]))
    off, _ = _family_channels(calibrated(override=[{"select": {"kind": "family"}, "style": "always_on"}]))
    share = lambda c: c["direct"] / max(c["direct"] + c["email"], 1)
    assert share(on) > share(off) + 0.05, (on, off)


def test_era_shift_moves_personal_mail_off_email():
    spec = calibrated()
    a, _ = _family_channels(copy.deepcopy(spec))
    spec["setting"]["era_offchannel"] = [0.0, 0.0]
    b, _ = _family_channels(spec)
    assert a["direct"] / max(a["email"] + a["direct"], 1) > b["direct"] / max(b["email"] + b["direct"], 1)


# ------------------------------------------------------------------ 3. fidelity is execution, not identity
def test_fidelity_does_not_change_the_specification():
    spec = load_spec(GUL)
    flipped = copy.deepcopy(spec)
    for g in flipped.get("groups", []) or []:
        if g.get("fidelity") == "low" and g.get("kind") not in ("list", "automated"):
            for m in g["members"][:20]:
                m["fidelity"] = "high"
    a = {x["id"]: x for x, _ in people(calibrated_spec(spec))}
    b = {x["id"]: x for x, _ in people(calibrated_spec(flipped))}
    for i in a:
        assert a[i]["society"]["role"] == b[i]["society"]["role"], i
        assert a[i]["society"]["style"] == b[i]["society"]["style"], i
        assert a[i]["society"]["style_draw"] == b[i]["society"]["style_draw"], i


def calibrated_spec(spec):
    spec = copy.deepcopy(spec)
    spec["calibration"] = {**(spec.get("calibration") or {}), "profile": "enron_v6", "archetypes": "sampled"}
    spec["generation"] = {**(spec.get("generation") or {}), "behavior": sorted(BEHAVIOR_V10), "seed": 1000}
    return apply_calibration(spec)


def test_promotion_keeps_identity_and_knowledge(gul):
    res = build(gul, seed=1, days=3)
    sim = res.sim
    sim.run(until=res.start + 1.5 * 1440)
    lo = next(x for x in sim.lofi.values() if (x.p.society or {}).get("relation") is not None)
    before_soc = copy.deepcopy(lo.p.society)
    t = sim.env.now
    known = set(sim.beliefs.B(lo.id, t))
    sim.promote(lo.id, reason="test")
    rt = sim.runtimes[lo.id]
    assert rt.p.society == before_soc  # same role, style and tendencies
    assert rt.p.traits.initiation_rate != 0.5  # realized, not the Traits() default
    assert set(sim.beliefs.B(lo.id, t)) == known  # same epistemic state
    sim.run(until=res.end)


# ------------------------------------------------------------------ 4. epistemics hold
def test_v10_run_has_no_unsupported_assertions_and_offchannel_carries_provenance(gul):
    res = build(gul, seed=2, days=4)
    sim = res.sim
    sim.run(until=res.end)
    assert sim.uar_report()["unsupported"] == 0
    direct = [a for a in sim.acts.values() if a.channel == "direct"]
    assert direct
    for act in direct[:200]:
        for r, rec in act.receptions.items():
            for c in rec.understood:
                if c in sim.world.claims:
                    p = sim.ledger.provenance(r, c)
                    assert p is not None  # acquired, with a record
    # off-channel only between people who know each other
    assert all(all(r in sim.phone_book[a.sender] for r in a.recipients) for a in direct)


def test_nobody_answers_graymail(gul):
    res = build(gul, seed=3, days=4)
    sim = res.sim
    sim.run(until=res.end)
    auto = {a for a, t in sim.actor_types.items() if t == "automated"}
    gm = [a for a in sim.acts.values() if a.sender in auto and (a.intent or "").startswith("graymail")]
    assert gm
    replies = [a for a in sim.acts.values() if a.in_reply_to and sim.acts.get(a.in_reply_to) is not None
               and sim.acts[a.in_reply_to].sender in auto]
    assert not replies


def test_handoff_respects_role_affordances():
    spec = calibrated(override=[{"select": {"kind": "family"}, "role": "retiree", "style": "delegator"}])
    for a, _ in people(spec):
        if a["society"]["relation"] is not None:
            assert a["society"]["role"]["handoff"] == ["family"]  # a retiree hands things to family, not staff
    staff = [a for a, _ in people(spec) if a.get("org") == "bayou"]
    assert all("colleague" in a["society"]["role"]["handoff"] for a in staff)


def test_v9_unchanged_without_society_switches():
    from simulator.engine.life import BEHAVIOR_V9
    spec = calibrated(behavior=BEHAVIOR_V9)
    assert not any("society" in a for a, _ in all_agent_entries(spec))
    assert "org_settings" in spec["calibration"]
