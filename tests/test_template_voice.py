"""sim-v1.2 template voice (rule mode) and the separate LLM reader model."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

from simulator.channels.email import own_text
from simulator.scenario.loader import build, load_spec
from simulator.slots.extractor import ANY_MARK
from simulator.slots.writer import PHRASE_BANKS, RenderContext, TemplateWriter, draw_habits, draw_voice
from simulator.tracking.corpus import duplicate_stats, write_corpus

SCEN = "simulator/scenario/scenarios/gulfstar_2026_staffed.yaml"
CLAIM = "The pipeline inspection moved to Friday"


class V11TemplateWriter(TemplateWriter):
    """The sim-v1.1 template writer: no voice in the context, so the certified (v1.1) text."""
    wants_voice = False


def act(speech_act="inform", sender="alice", act_id="a1", claims=("F1",), refs=(), **kw):
    base = dict(act_id=act_id, sender=sender, speech_act=speech_act, claims=claims, refs=refs, topics=("operations",),
                forward_of=None, task=None, meeting=None)
    return SimpleNamespace(**{**base, **kw})


def ctx(a, sender_name="Alice Moreno", voice=True, run_seed=3, to=("Bob Lin",)):
    v = draw_voice(run_seed, a.sender) if voice else None
    return RenderContext(act=a, sender_name=sender_name, recipient_names=list(to), claim_text={"F1": CLAIM},
                         voice=v, run_seed=run_seed)


def rule_run(tmp, writer=None, seed=1, days=6):
    res = build(load_spec(SCEN), seed=seed, days=days, **({"writer": writer} if writer else {}))
    res.sim.run(until=res.end, plan_from=0.0)
    write_corpus(res, tmp)
    return res.sim, [json.loads(x) for x in (tmp / "answer_key" / "messages.jsonl").open()]


def test_habits_and_voice_are_stable_per_agent_and_differ_between_agents():
    assert draw_habits(3, "alice") == draw_habits(3, "alice")
    assert draw_habits(3, "alice") != draw_habits(3, "bob")
    assert draw_habits(4, "alice") != draw_habits(3, "alice")
    h = draw_habits(3, "alice")
    assert set(h["pref"]) == set(PHRASE_BANKS)
    assert all(abs(sum(w) - 1) < 1e-9 and len(w) == len(PHRASE_BANKS[b]) for b, w in h["pref"].items())


def test_render_is_deterministic_per_seed_and_keeps_the_v11_subject():
    w = TemplateWriter()
    for sa in ("inform", "acknowledge", "social", "question", "request", "accept", "propose", "answer"):
        a = act(sa, claims=() if sa in ("acknowledge", "social", "question") else ("F1",))
        r1, r2 = w.render(ctx(a)), TemplateWriter().render(ctx(a))
        assert (r1.subject, r1.body) == (r2.subject, r2.body)
        assert r1.subject == w.render(ctx(a, voice=False)).subject
    a = act("inform")
    assert len({TemplateWriter().render(ctx(a, run_seed=s)).body for s in range(20)}) > 10


def test_same_content_from_different_agents_is_rarely_identical():
    w = TemplateWriter()
    for sa, claims in (("acknowledge", ()), ("social", ()), ("inform", ("F1",)), ("question", ())):
        bodies = [w.render(ctx(act(sa, sender=f"p{i}", act_id=f"x{i}", claims=claims), sender_name=f"P{i} Smith"))
                  .body for i in range(60)]
        assert len(set(bodies)) >= 50, (sa, len(set(bodies)))
        # without a voice (sim-v1.1) the same acts collapse onto a handful of texts
        old = [w.render(ctx(act(sa, sender=f"p{i}", act_id=f"x{i}", claims=claims), sender_name="P Smith",
                            voice=False)).body for i in range(60)]
        assert len(set(old)) < len(set(bodies))


def test_voiced_text_states_claims_verbatim_without_tags():
    w = TemplateWriter()
    for i in range(50):
        a = act("inform", sender=f"p{i}", act_id=f"y{i}")
        r = w.render(ctx(a, sender_name=f"P{i} Smith"))
        assert CLAIM in r.body and not ANY_MARK.search(r.body)


def test_certified_fallback_is_the_v11_text():
    a = act("social", claims=())
    assert TemplateWriter().render(ctx(a, voice=False)).body == V11TemplateWriter().render(ctx(a, voice=False)).body


def test_voice_leaves_rule_mode_structure_unchanged_and_cuts_duplicates(tmp_path):
    sim_new, new = rule_run(tmp_path / "v12")
    sim_old, old = rule_run(tmp_path / "v11", writer=V11TemplateWriter())
    keys = ("message_id", "act_id", "sender", "to", "cc", "subject", "date", "thread_id", "in_reply_to", "meta")
    assert [{k: m[k] for k in keys} for m in new] == [{k: m[k] for k in keys} for m in old]
    assert sum(a["body"] != b["body"] for a, b in zip(new, old)) > len(new) / 2
    d_new = duplicate_stats(sim_new, [m for m in sim_new.messages.values() if not m.warmup])
    d_old = duplicate_stats(sim_old, [m for m in sim_old.messages.values() if not m.warmup])
    # Duplication is a behavioral diagnostic (no acceptance threshold): the voice moves the corpus toward
    # idiolect -- fewer texts shared across senders, more of each sender's own repeated phrasings.
    assert d_new["exact_rate"] < d_old["exact_rate"]
    assert d_new["idiolect_ratio"] > d_old["idiolect_ratio"]
    for d in (d_new, d_old):
        assert {"within_rate", "idiolect_ratio", "by_sentences", "top_shared"} <= set(d)
    assert all(own_text(m["body"]).strip() for m in new)


# ------------------------------------------------------------------ LLM reader routing
def args(**kw):
    base = dict(llm_cache=None, replay=False, decision="rule", decision_weights=None, writer="llm", reader="llm",
                p_misread=0.05, llm_url="http://w", llm_model="archetype", llm_no_think=False, seed=1,
                conveyance_url=None, conveyance_model=None, reader_url=None, reader_model=None)
    return SimpleNamespace(**{**base, **kw})


def test_reader_defaults_to_the_conveyance_model_and_never_the_writer_adapter():
    from simulator.generate import make_slots
    kw = make_slots(args(conveyance_url="http://c", conveyance_model="pkg-sim"))
    assert (kw["writer"].url, kw["writer"].model) == ("http://w", "archetype")
    assert (kw["reader"].url, kw["reader"].model, kw["reader"].source) == ("http://c", "pkg-sim", "conveyance")
    kw = make_slots(args(conveyance_model="pkg-sim", reader_model="base", reader_url="http://r"))
    assert (kw["reader"].url, kw["reader"].model, kw["reader"].source) == ("http://r", "base", "reader")


def test_reader_falls_back_to_the_writer_model_with_a_warning(capsys):
    from simulator.generate import make_slots
    kw = make_slots(args())
    assert (kw["reader"].model, kw["reader"].source) == ("archetype", "llm")
    assert "[reader] warning" in capsys.readouterr().out


def test_reader_calls_go_to_the_reader_model_and_writer_calls_to_the_writer_model():
    from simulator.generate import make_slots
    kw = make_slots(args(conveyance_url="http://c", conveyance_model="pkg-sim"))
    seen = []

    def chat(url, model, prompt, max_tokens, seed, *a, **k):
        seen.append((url, model, "writer" if "Write" in prompt or "write" in prompt[:400] else "reader"))
        return {"text": '{"stated": ["S1"], "other": [], "act": "inform"}' if url == "http://c"
                else "Quick note.\n" + CLAIM, "usage": {}}
    kw["writer"].chat = kw["reader"].chat = chat
    res = build(load_spec(SCEN), seed=1, days=4, writer=kw["writer"], reader=kw["reader"])
    res.sim.run(until=res.end, plan_from=0.0)
    w_calls, r_calls = kw["writer"].calls, kw["reader"].calls
    assert w_calls and r_calls
    by_url = {u: {m for uu, m, _ in seen if uu == u} for u, _, _ in seen}
    assert by_url == {"http://w": {"archetype"}, "http://c": {"pkg-sim"}}
    assert len([s for s in seen if s[0] == "http://w"]) == len(w_calls)


def test_personal_repertoire_is_stable_personal_and_scenario_controlled():
    """H11: each person realizes the shared phrase banks in their own wording, drawn once: stable for the person,
    different between people, the bank itself when the scenario sets every repertoire rate to zero."""
    from simulator.slots.writer import REPERTOIRE_LEADS, personal_repertoire
    a, b = personal_repertoire(3, "alice"), personal_repertoire(3, "bob")
    assert a == personal_repertoire(3, "alice") and set(a) == set(PHRASE_BANKS)
    assert all(len(a[k]) == len(PHRASE_BANKS[k]) for k in PHRASE_BANKS)
    people = [personal_repertoire(3, f"p{i}") for i in range(40)]
    for bank in ("accept", "acknowledge", "decline", "social_line"):
        for j in range(len(PHRASE_BANKS[bank])):
            forms = {r[bank][j] for r in people}
            assert len(forms) > 1  # strangers word the same phrase differently ...
            assert sum(r[bank][j] == PHRASE_BANKS[bank][j] for r in people) >= 3  # ... and the bare form recurs
    zero = {"form": {"repertoire": {"lead": 0, "tail": 0, "swap": 0, "expand": 0}}}
    assert personal_repertoire(3, "alice", zero) == {k: list(v) for k, v in PHRASE_BANKS.items()}
    # placeholders survive, and a decline never opens on an agreeing particle
    for r in people:
        for bank, forms in r.items():
            for f, tpl in zip(forms, PHRASE_BANKS[bank]):
                assert sorted(re.findall(r"\{\w+\}", f)) == sorted(re.findall(r"\{\w+\}", tpl))
        assert not any(f.startswith(REPERTOIRE_LEADS["agree"]) and not t.startswith(REPERTOIRE_LEADS["agree"])
                       for f, t in zip(r["decline"], PHRASE_BANKS["decline"]))
        # a tail is a clause in the person's own line, never an added sentence
        for bank in PHRASE_BANKS:
            for f, t in zip(r[bank], PHRASE_BANKS[bank]):
                assert len(re.findall(r"[.!?](\s|$)", f)) <= len(re.findall(r"[.!?](\s|$)", t)) or "{" in t, (t, f)


def _arch_ctx(sender, speech_act="accept"):
    from simulator.slots.writer import RenderContext
    params = {**{"source": "archetype"}, "form": {"act_words": {speech_act: 5}}}
    w = {"verbosity": 1.0, "greeting": 0.5, "signoff": 0.5, "questions": 1.0}
    v = draw_voice(3, sender, "neutral", params, writing=w)
    a = act(speech_act, sender=sender, act_id=f"{sender}-1", claims=())
    return RenderContext(act=a, sender_name="Alice Moreno", recipient_names=["Bob Lin"], claim_text={}, voice=v,
                         run_seed=3, voice_params=params)


def test_the_repertoire_belongs_to_the_person_and_both_writers_use_it():
    """H11: the person's phrasing habits are part of their voice; the template realizes them and the LLM writer
    is told the same wording -- the person's most preferred realizations for the act's own bank."""
    from simulator.slots.writer import LLMWriter, realize_phrasing
    for sa, bank in (("accept", "accept"), ("acknowledge", "acknowledge")):
        c = _arch_ctx("alice", sa)
        h = c.voice["habits"]
        tw = TemplateWriter()
        assert tw.habits_of(c)["real"] == realize_phrasing(h["phrasing"])  # the template reads the voice
        real, pref = realize_phrasing(h["phrasing"])[bank], h["pref"][bank]
        fav = real[max(range(len(real)), key=lambda i: pref[i])]
        assert f'"{fav}"' in LLMWriter("http://stub").prompt(c)
    # two people are told different wording
    p1 = LLMWriter("http://stub").prompt(_arch_ctx("alice"))
    p2 = LLMWriter("http://stub").prompt(_arch_ctx("bob"))
    assert p1 != p2


def test_phrasing_text_states_habits_and_never_asks_for_added_sentences():
    from simulator.slots.writer import phrasing_text
    for i in range(40):
        h = _arch_ctx(f"p{i}").voice["habits"]
        t = phrasing_text(h, "accept").lower()
        assert t.startswith("if this is a short reply, the sender would word it like")
        assert not re.search(r"\b(add|append|include|end with|close with)\b", t)
        # H12: no vocabulary list, no exclamation habit (a per-email form decision now), no wording for content acts
        assert "where others write" not in t and "exclamation" not in t
        for sa in ("inform", "request", "question", "answer", "propose", "forward"):
            assert "word it like" not in phrasing_text(h, sa)


def test_exclamation_is_one_per_email_draw_shared_by_both_writers():
    """H12: the person's exclamation habit becomes a per-email decision in the email's form; the template ends
    exactly one phrase with "!" when drawn and none otherwise, and the LLM writer is told the same decision."""
    from simulator.slots.writer import LLMWriter, email_form
    seen = {True: 0, False: 0}
    for i in range(120):
        c = _arch_ctx(f"q{i}", "accept")
        c.voice["habits"]["exclaim"] = 0.5
        f = email_form(c)
        assert f == email_form(c)  # one draw per act
        seen[f["exclaim"]] += 1
        body = TemplateWriter().render(c).body.split("\n-----")[0]
        own = "\n".join(ln for ln in body.splitlines() if ln.strip() != "Thanks!")  # a bank sign-off, not a habit
        assert own.count("!") <= (1 if f["exclaim"] else 0)
        prompt = LLMWriter("http://stub").prompt(c)
        assert ("One exclamation mark is natural here." in prompt) == f["exclaim"]
        assert ("End no sentence with an exclamation mark." in prompt) == (not f["exclaim"])
    assert seen[True] > 20 and seen[False] > 20
