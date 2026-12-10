"""sim-v1.1 writer voice: per-email seeds, per-agent voices, own-email examples, duplicate stats."""

from __future__ import annotations

import hashlib
import itertools
import re
from types import SimpleNamespace

from simulator.channels.email import own_text
from simulator.scenario.loader import build, load_spec
from simulator.slots.writer import LLMWriter, draw_voice, email_seed
from simulator.tracking.corpus import duplicate_stats, write_corpus

SCEN = "simulator/scenario/scenarios/gulfstar_2026_staffed.yaml"
EXAMPLES_HEAD = "Recent emails this sender wrote, for voice only; do not repeat their content or facts:\n"


def recording_chat(calls):
    """Deterministic fake LLM: a body that depends on the prompt; records the call's seed and kwargs."""
    def chat(url, model, prompt, max_tokens, seed, *a, **kw):
        calls.append({"prompt": prompt, "seed": seed, "kw": kw})
        head = prompt.split("\n\nThe message being replied to:")[0]
        facts = [ln[2:] for ln in head.splitlines() if ln.startswith("- ")]
        h = hashlib.sha256(prompt.encode()).hexdigest()[:8]
        return {"text": f"Note {h}.\n" + "\n".join(f"Noting: {f}" for f in facts) + "\nThanks", "usage": {}}
    return chat


def llm_run(tmp, seed=1, **voice):
    calls = []
    w = LLMWriter("http://fake", chat=recording_chat(calls), seed=seed)
    spec = load_spec(SCEN)
    if voice:
        spec["generation"] = {**(spec.get("generation") or {}), "writer_voice": voice}
    res = build(spec, seed=seed, days=6, writer=w)
    res.sim.run(until=res.end, plan_from=0.0)
    write_corpus(res, tmp)
    return res.sim, w, calls


def test_email_seeds_are_unique_and_order_independent():
    keys = list(itertools.product(range(3), ("alice", "bob", "carol"), ("a1", "a2", "a3", "a4"), range(4)))
    seeds = [email_seed(*k) for k in keys]
    assert len(set(seeds)) == len(seeds)
    assert all(0 <= s < 2 ** 31 for s in seeds)
    assert all(email_seed(*k) % 16 == k[3] for k in keys)  # the attempt is the low 4 bits
    assert [email_seed(*k) for k in reversed(keys)] == seeds[::-1]  # a pure function: order does not matter


def test_voices_differ_between_agents_and_are_stable_per_agent():
    a1, a2 = draw_voice(7, "alice"), draw_voice(7, "alice")
    assert a1 == a2  # drawn from the agent's own derived stream: stable
    b = draw_voice(7, "bob")
    assert a1 != b
    same_card = [draw_voice(7, f"p{i}", "enron_high-reply_rate_0") for i in range(20)]
    assert len({(v["words"], v["greeting"], v["temperature"]) for v in same_card}) == 20  # same archetype, own voices
    assert all(0.6 <= v["temperature"] <= 1.0 for v in same_card)
    assert draw_voice(8, "alice") != a1  # a new run draws new voices


def test_llm_writer_uses_per_email_seed_own_temperature_and_own_examples(tmp_path):
    sim, w, calls = llm_run(tmp_path / "r")
    assert len(calls) > 50
    seen_seeds = set()
    with_examples = 0
    for log, call in zip(w.calls, calls):
        act = sim.acts[log["act_id"]]
        assert call["seed"] == email_seed(1, act.sender, act.act_id, log["attempt"])
        seen_seeds.add(call["seed"])
        assert call["kw"]["temperature"] == sim.voices[act.sender]["temperature"]
        if EXAMPLES_HEAD not in call["prompt"]:
            continue
        with_examples += 1
        block = call["prompt"].split(EXAMPLES_HEAD, 1)[1].split("\nDo not state")[0].split("\n\nThe message")[0]
        block = re.split(r"\nStart with one line|\nWrite only the email body", block)[0]
        own = [own_text(sim.messages[sim.acts[x].message_id].body) for x in sim.sent_by[act.sender]
               if x != act.act_id and sim.acts[x].message_id]
        others = [own_text(m.body) for m in sim.messages.values() if m.sender != act.sender]
        for ex in block.split("\n---\n"):
            ex = ex.strip()
            assert any(" ".join(o.split()).startswith(ex) for o in own), ex
            assert not any(" ".join(o.split()).startswith(ex) for o in others if o not in own)
    assert len(seen_seeds) == len(calls)  # no two LLM calls share a seed
    assert with_examples > 10  # agents that already wrote see their own emails
    assert (tmp_path / "r" / "answer_key" / "voices.json").exists()


def test_examples_can_be_turned_off(tmp_path):
    _, _, calls = llm_run(tmp_path / "r", examples=0)
    assert calls and not any(EXAMPLES_HEAD in c["prompt"] for c in calls)


def test_rule_mode_ignores_llm_only_voice_parameters(tmp_path):
    """sim-v1.2: rule mode draws voices (the template writer uses them), but the LLM-only parameters
    (temperature, own-email examples) leave its text unchanged; a greeting and sign-off spread changes it (the
    template follows the person's form, never a length: its length is its content)."""
    def rule(tmp, **voice):
        spec = load_spec(SCEN)
        if voice:
            spec["generation"] = {**(spec.get("generation") or {}), "writer_voice": voice}
        res = build(spec, seed=1, days=6)
        res.sim.run(until=res.end, plan_from=0.0)
        write_corpus(res, tmp)
        return res.sim, (tmp / "answer_key" / "messages.jsonl").read_text()
    sim, a = rule(tmp_path / "a")
    _, b = rule(tmp_path / "b", temp_mean=0.95, examples=5)
    _, c = rule(tmp_path / "c", rate_sd=1.5)
    assert a == b and a != c
    assert sim.voices and (tmp_path / "a" / "answer_key" / "voices.json").exists()


def test_duplicate_stats_counts_only_cross_sender_copies():
    msg = lambda mid, s, body: SimpleNamespace(message_id=mid, sender=s, body=body)  # noqa: E731
    long = " ".join(f"word{i}" for i in range(40)) + " friday"
    near = long.replace("friday", "monday")  # one changed word at the end: 5-gram Jaccard 36/38
    msgs = [msg("1", "alice", "Thanks, got it."), msg("2", "bob", "Thanks,  got it.\n"),  # exact, two senders
            msg("3", "carol", "Something else entirely here today."),
            msg("4", "carol", "Something else entirely here today."),  # one sender repeating: not a duplicate
            msg("5", "dave", long), msg("6", "erin", near),  # near-duplicate across senders
            msg("7", "bot", "Thanks, got it."),  # automated sender: excluded
            msg("8", "frank", "Reply text\n\n----- Original message -----\n> Thanks, got it.")]
    sim = SimpleNamespace(actor_types={**{s: "human" for s in "alice bob carol dave erin frank".split()},
                                       "bot": "automated"}, lists={})
    d = duplicate_stats(sim, msgs)
    assert d["messages"] == 7
    assert d["exact_groups"] == 1 and d["exact_messages"] == 2
    assert d["near_messages"] == 4  # messages 1, 2 (exact) and 5, 6 (near)
