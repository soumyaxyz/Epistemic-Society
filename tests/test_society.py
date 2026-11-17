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

GUL = "simulator/scenario/scenarios/gulfstar_2026_staffed.yaml"
MER = "simulator/scenario/scenarios/meridian_2001_staffed.yaml"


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


def test_inbox_reading_sees_only_the_email(gul):
    """The mail client and the glance decide from the rendered message and the mailbox's own history; the
    sender's true kind is never read: relabelling every automated sender as a human changes neither."""
    from simulator.society import inbox as IB
    res = build(gul, seed=3, days=3)
    sim = res.sim
    sim.run(until=res.end)
    trk = [a for a in res.tracked if a in sim.runtimes]
    msgs = [(a, sim.messages[e.message_id]) for a in trk for e in sim.mailboxes[a].folder("inbox")][:400]
    before = [(IB.perceived_bulk(sim, a, m), IB.client_folder(sim, a, m)) for a, m in msgs]
    assert {f for _, f in before} == {"primary", "other"}
    sim.actor_types = {k: "human" for k in sim.actor_types}
    assert [(IB.perceived_bulk(sim, a, m), IB.client_folder(sim, a, m)) for a, m in msgs] == before


@pytest.fixture(scope="module")
def gul_run(gul):
    res = build(gul, seed=3, days=5)
    res.sim.run(until=res.end)
    return res


def _inbox(res):
    sim = res.sim
    return [(a, e, sim.messages[e.message_id]) for a in res.tracked if a in sim.runtimes
            for e in sim.mailboxes[a].folder("inbox")]


def test_client_files_at_delivery_and_other_is_never_triaged(gul_run):
    """Priority inbox (2026): the client files each message when it arrives; mail under Other is not glanced at
    message by message. It is seen only on a look into that folder, and read only if opened there."""
    sim = gul_run.sim
    rows = _inbox(gul_run)
    gl = sim.__dict__.get("glances", {})
    gm = [e for a, e, m in rows if m.sender.startswith("gm_")]
    hu = [e for a, e, m in rows if m.sender in sim.profiles]
    assert sum(e.tab == "other" for e in gm) / len(gm) > 0.5  # most graymail is filed away
    assert sum(e.tab == "other" for e in hu) / len(hu) < 0.2  # most mail from people is not
    assert any(e.tab == "primary" for e in gm)  # the client makes mistakes
    other = [(a, e) for a, e, m in rows if e.tab == "other"]
    never_seen = [1 for a, e in other if (a, e.message_id) not in gl]
    assert len(never_seen) > 0.3 * len(other)  # the shortcut: no per-message triage of Other
    for a, e, m in rows:
        g = gl.get((a, e.message_id))
        if g is not None:
            assert g["how"] == ("folder" if e.tab == "other" else "list")
        if e.tab == "other" and e.read_at is not None:
            assert g is not None and g["open"] and e.surfaced_at is not None and e.read_at >= e.surfaced_at
    assert sim.__dict__.get("other_visits")  # some people looked into the folder


def test_a_look_into_other_is_one_batch_glance(gul_run):
    from simulator.society import inbox as IB
    sim = gul_run.sim
    a = max((x for x in gul_run.tracked if x in sim.runtimes), key=lambda x: len(sim.mailboxes[x].other_unseen()))
    unseen = sim.mailboxes[a].other_unseen()
    assert unseen
    n0 = len(sim.glances)
    opened = IB.inspect_other(sim, a)
    assert len(sim.glances) - n0 == min(len(unseen), IB.OTHER_SCAN)
    assert not sim.mailboxes[a].other_unseen()
    assert all(e.dismissed or e in opened for e in unseen)
    assert all(e.surfaced_at is not None and e in sim.mailboxes[a].in_view() for e in opened)


def test_graymail_is_mostly_unread_and_rarely_answered(gul_run):
    sim = gul_run.sim
    rows = _inbox(gul_run)
    cut = sim.env.now - 2 * 1440.0  # mail that had two days to be read
    gm = [e for a, e, m in rows if m.sender.startswith("gm_") and e.delivered_at < cut]
    hu = [e for a, e, m in rows if m.sender in sim.profiles and e.delivered_at < cut]
    assert gm and hu
    read_gm = sum(e.read_at is not None for e in gm) / len(gm)
    read_hu = sum(e.read_at is not None for e in hu) / len(hu)
    assert read_gm < 0.35 and read_gm < read_hu, (read_gm, read_hu)
    auto = {k for k in sim.messages if sim.messages[k].sender.startswith("gm_")}
    replies = [a for a in sim.acts.values() if a.channel == "email" and a.in_reply_to
               and sim.acts.get(a.in_reply_to) is not None and sim.acts[a.in_reply_to].message_id in auto]
    assert len(replies) <= 0.01 * len(gm)  # people judge from the email; a mistaken reply stays possible


def test_unopened_mail_is_never_acquired(gul_run):
    sim = gul_run.sim
    gl = sim.__dict__.get("glances", {})
    n = 0
    for a, e, msg in _inbox(gul_run)[:6000]:
        g = gl.get((a, e.message_id))
        if g is not None and g["open"]:
            continue
        n += 1
        assert e.read_at is None
        for c in msg.meta.get("claims", []):
            p = sim.ledger.provenance(a, c)
            assert p is None or (p.source_artifact != e.message_id and msg.act_id not in p.parents)  # nothing learned from it
    assert n


def test_scanning_opening_and_reading_are_separate_stages(gul_run):
    """Scanned (subject seen) -> opened (clicked) -> read through (acquisition) -> replied. A skimmed message
    was opened and closed: nothing learned from it, never answered."""
    sim = gul_run.sim
    gl = sim.__dict__.get("glances", {})
    replied = {(x.sender, sim.acts[x.in_reply_to].message_id) for x in sim.acts.values()
               if x.channel == "email" and x.in_reply_to and x.in_reply_to in sim.acts}
    skimmed = 0
    for a, e, msg in _inbox(gul_run):
        g = gl.get((a, e.message_id))
        if e.read_at is not None:
            assert e.opened_at is not None and g is not None and g["open"]
        if e.opened_at is not None:
            assert g is not None and g["open"]
        if e.opened_at is not None and e.read_at is None:
            skimmed += 1
            assert (a, e.message_id) not in replied
            for c in msg.meta.get("claims", []):
                p = sim.ledger.provenance(a, c)
                assert p is None or (p.source_artifact != e.message_id and msg.act_id not in p.parents)
    assert skimmed


def test_the_inbox_shows_history_and_folder():
    """Two visible cues: a sender that keeps writing to me and that I never answered looks like a mailer, and a
    message seen inside Other looks like bulk mail to the person."""
    from simulator.society import inbox as IB
    res = build(calibrated(), seed=3, days=4)
    sim = res.sim
    sim.run(until=res.end)
    rep = [(a, mid) for (a, mid), n in sim._prior_n.items() if n >= IB.REPEAT_MIN
           and not IB.knows(sim, a, sim.messages[mid].sender)]
    assert rep
    a, mid = rep[0]
    assert IB.cues(sim, a, sim.messages[mid])["repeat"]
    m = sim.messages[mid]
    assert IB.perceived_bulk(sim, a, m, folder=True) > IB.perceived_bulk(sim, a, m)


def test_some_people_open_almost_no_graymail_and_not_everyone(gul):
    """A 1-2% opener is in the population, without being imposed on it."""
    o = [a["society"]["inbox"]["bulk_open"] for a, _ in people(gul)]
    low = np.mean([x <= 0.02 for x in o])
    assert 0.1 < low < 0.9, low
    assert max(o) > 0.2


def test_no_client_filter_in_2001():
    """A 2001 inbox has no priority inbox: nothing is filed under Other and every message is glanced at."""
    from simulator.society import inbox as IB

    class Fake:
        behavior = frozenset({"priority_inbox", "inbox_triage"})
        run_seed = 1
    s = Fake()
    s.era_year = 2001
    assert IB.client_folder(s, "a", None) == "primary"
    res = build(calibrated(MER), seed=3, days=3)
    sim = res.sim
    sim.run(until=res.end)
    rows = _inbox(res)
    assert rows and all(e.tab == "primary" for a, e, m in rows)
    assert sim.glances and all(g["how"] == "list" for g in sim.glances.values())
    assert not sim.__dict__.get("other_visits")


def test_priority_inbox_ablation_leaves_per_message_triage(gul):
    spec = calibrated(behavior=tuple(b for b in BEHAVIOR_V10 if b != "priority_inbox"))
    res = build(spec, seed=3, days=3)
    sim = res.sim
    sim.run(until=res.end)
    assert all(e.tab == "primary" for a, e, m in _inbox(res))
    assert sim.glances


def test_inbox_tendencies_are_the_role_x_style_cross(gul):
    """How readily a person opens bulk-looking mail, how often they look into Other and how much they sign up
    for are role x style at any fidelity; the run reads exactly what the scenario entry says."""
    from simulator.society import graymail as GM
    from simulator.society import inbox as IB
    by_ctx = collections.defaultdict(list)
    for a, g in people(gul):
        soc = a["society"]
        sty, box = soc["style_draw"], soc["inbox"]
        odds, visits = R.inbox_effect(soc["role"]["context"])
        o = sty["bulk_open"] / (1 - sty["bulk_open"]) * odds
        assert math.isclose(box["bulk_open"], o / (1 + o), abs_tol=1e-4), a["id"]
        assert math.isclose(box["other_visits"], sty["other_visits"] * visits, abs_tol=1e-4), a["id"]
    planned = copy.deepcopy(gul)
    GM.plan(planned, 3, 2026)
    for a, g in people(planned):  # sign-ups: role load x the person's style, nothing else
        soc = a["society"]
        by_ctx[soc["role"]["context"]].append(soc["graymail"]["rate_per_weekday"] / soc["style_draw"]["subscriptions"])
    assert by_ctx
    for ctx, v in by_ctx.items():
        assert max(v) / min(v) < 1.01, ctx
    assert len({a["society"]["inbox"]["bulk_open"] for a, _ in people(gul)}) > 100  # people differ
    sim = build(gul, seed=3, days=1).sim
    seen = 0
    for a, g in people(gul):
        if a["id"] in sim.profiles:
            seen += 1
            assert IB.curiosity(sim, a["id"]) == a["society"]["inbox"]["bulk_open"]
            assert math.isclose(IB.visit_rate(sim, a["id"]),
                                IB.OTHER_VISITS_PER_DAY * a["society"]["inbox"]["other_visits"])
    assert seen > 100
    assert IB.curiosity(sim, "nobody") == S.BASE["bulk_open"] == 0.05 and IB.visit_rate(sim, "nobody") == 0.25


def test_style_and_role_interventions_move_inbox_behavior():
    fam = {"kind": "family"}
    hi = calibrated(override=[{"select": fam, "role": "unemployed", "style": "always_on"}])
    lo = calibrated(override=[{"select": fam, "role": "unemployed", "style": "minimal_offchannel"}])
    st = calibrated(override=[{"select": fam, "role": "school_student", "style": "always_on"}])
    f = lambda spec: {a["id"]: a["society"] for a, _ in people(spec) if a["society"]["relation"] is not None}
    fh, fl, fs = f(hi), f(lo), f(st)
    ids = sorted(fh)
    assert ids
    # style moves it, role held
    assert all(fh[i]["role"] == fl[i]["role"] for i in ids)
    assert np.mean([fh[i]["inbox"]["bulk_open"] for i in ids]) > \
        np.mean([fl[i]["inbox"]["bulk_open"] for i in ids]) + 0.1
    assert np.median([fh[i]["inbox"]["other_visits"] / fl[i]["inbox"]["other_visits"] for i in ids]) > 3
    assert np.median([fl[i]["style_draw"]["subscriptions"] for i in ids]) < \
        np.median([fh[i]["style_draw"]["subscriptions"] for i in ids])
    # role moves it, style held
    assert all(fh[i]["style_draw"] == fs[i]["style_draw"] for i in ids)
    assert all(fh[i]["inbox"]["bulk_open"] > fs[i]["inbox"]["bulk_open"] for i in ids)
    assert all(fh[i]["inbox"]["other_visits"] > fs[i]["inbox"]["other_visits"] for i in ids)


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
