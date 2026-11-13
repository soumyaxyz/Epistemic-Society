"""Thread mechanics: continuation with fatigue, general forwarding, reply odds, archetype multipliers."""

from types import SimpleNamespace

from simulator.engine import lofi as L
from simulator.scenario import calibration as C
from simulator.scenario import org_archetypes as OA


def _chain(n):
    acts = {}
    prev = None
    for i in range(n):
        acts[f"a{i}"] = SimpleNamespace(in_reply_to=prev)
        prev = f"a{i}"
    return SimpleNamespace(acts=acts), acts[prev]


def test_thread_depth_counts_messages_above():
    sim, last = _chain(5)
    assert L.thread_depth(sim, last) == 4


def test_continuation_falls_with_depth_and_is_capped():
    sim, a1 = _chain(1)
    sim5, a5 = _chain(6)
    assert L.p_continue(sim, a1, 0.9, 0.9) == 0.9
    assert abs(L.p_continue(sim5, a5, 0.9, 0.9) - 0.9 * 0.9 ** 5) < 1e-12
    assert L.p_continue(sim, a1, 3.0, 1.0) == L.P_MAX


def test_load_threads_legacy_without_profile_and_overrides():
    assert C.load_threads({}) == {"continue_p": 0.0, "forward_rate": 0.0, "reply_odds": 1.0, "fatigue": 0.85,
                                     "recipient_beta": 2.0,
                                     "session_alpha": 0.5, "session_beta_min": 45.0,
                                     "forward_propensity": 0.3}
    t = C.load_threads({"profile": "enron_v3", "threads": {"continue_p": 0.5}})
    assert t["continue_p"] == 0.5 and t["reply_odds"] < 1.0 and t["forward_rate"] > 0.0


def test_lofi_params_accept_thread_fields():
    p = L.LofiParams.from_layers({"continue_p": 0.4, "forward_rate": 0.1}, {"continue_mult": 1.5, "reply_mult": 0.7})
    assert (p.continue_p, p.forward_rate, p.continue_mult, p.reply_mult) == (0.4, 0.1, 1.5, 0.7)


def test_archetype_thread_settings_reach_people():
    spec = {"organizations": [{"id": "u", "name": "Tidewater State University"}]}
    human = {"id": "h", "org": "u", "traits": {"continue_p": 0.5, "forward_rate": 0.1, "responsiveness": 1.0}}
    low = {"id": "l", "org": "u", "reactive": {}}
    rec = OA.apply(spec, [human], [low], seed=0)
    assert rec["organizations"]["u"]["archetype"] == "university"
    t, r = human["traits"], low["reactive"]
    assert t["forward_rate"] != 0.1 and "reply_mult" in t and t["responsiveness"] != 1.0
    assert {"continue_mult", "forward_mult", "reply_mult", "latency_mult"} <= set(r)
    # the university centre: slower, forwards more, answers less
    c = OA.ARCHETYPES["university"]["centre"]
    assert c["latency"] > 1 and c["forward"] > 1 and c["reply"] < 1
