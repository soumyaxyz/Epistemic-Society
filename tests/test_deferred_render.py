"""Deferred, concurrent rendering reproduces the sequential LLM-writer run exactly (deterministic fake LLM)."""

from __future__ import annotations

import hashlib
import json
import re

from simulator.engine.deferred_render import rerender
from simulator.scenario.loader import build, load_spec
from simulator.slots.writer import LLMWriter
from simulator.tracking.corpus import write_corpus

SCEN = "simulator/scenario/scenarios/houston_oil_2025.yaml"


def fake_chat(drop_first: bool = False):
    """A deterministic 'LLM': restates the prompt's tagged facts and questions in its own words."""
    def chat(url, model, prompt, max_tokens, seed, *a, **kw):
        tags = re.findall(r"\[([#?][A-Za-z0-9_.:\-]+)\]", prompt.split("\n\nThe message being replied to:")[0])
        if drop_first and seed == 0 and tags:  # first attempt omits a fact: deferred mode must regenerate
            tags = tags[1:]
        h = hashlib.sha256(prompt.encode()).hexdigest()[:8]
        body = f"Quick note ({h}).\n" + "\n".join(f"Noting this [{t}]." for t in tags) + "\nThanks"
        return {"text": body, "usage": {}}
    return chat


def run(tmp, deferred: bool, chat):
    spec = load_spec(SCEN)
    w = LLMWriter("http://fake", chat=chat, seed=0)
    res = build(spec, seed=1, days=6, **({} if deferred else {"writer": w}))
    res.sim.run(until=res.end, plan_from=0.0)
    st = rerender(res.sim, w, lambda m: m.sender in res.sim.runtimes and m.sender not in res.sim.lofi,
                  workers=8) if deferred else None
    write_corpus(res, tmp)
    msgs = (tmp / "answer_key" / "messages.jsonl").read_text()
    know = (tmp / "answer_key" / "knowledge.jsonl").read_text()
    return msgs, know, res, st


def test_deferred_equals_sequential(tmp_path):
    ms, ks, rs, _ = run(tmp_path / "seq", False, fake_chat())
    md, kd, rd, st = run(tmp_path / "def", True, fake_chat())
    assert st["committed"] > 50 and st["waves"] >= 2
    assert md == ms and kd == ks
    assert [x["outcome"] for x in rd.sim.audit_log] == [x["outcome"] for x in rs.sim.audit_log]


def test_deferred_regenerates_an_attempt_that_omits_a_fact(tmp_path):
    _, _, _, st = run(tmp_path / "d", True, fake_chat(drop_first=True))
    assert st["llm_attempts"] > st["committed"] + st["fallback"]  # some messages needed a second attempt
    md = [json.loads(l) for l in (tmp_path / "d" / "answer_key" / "messages.jsonl").open()]
    assert any(m["writer"] == "llm" for m in md)
