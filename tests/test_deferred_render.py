"""Deferred, concurrent rendering reproduces the sequential LLM-writer run exactly (deterministic fake LLM)."""

from __future__ import annotations

import hashlib
import json
import re

from simulator.engine.deferred_render import rerender
from simulator.scenario.loader import build, load_spec
from simulator.slots.writer import LLMWriter
from simulator.tracking.corpus import write_corpus

SCEN = "simulator/scenario/scenarios/gulfstar_2026_staffed.yaml"


def fake_chat(drop_first: bool = False):
    """A deterministic 'LLM': restates the prompt's facts (the "- " lines) in its own words. With
    drop_first, a first attempt that has facts to convey leaves one out (marked "(draft)")."""
    def chat(url, model, prompt, max_tokens, seed, *a, **kw):
        head = prompt.split("\n\nThe message being replied to:")[0]
        facts = [ln[2:] for ln in head.splitlines() if ln.startswith("- ")]
        draft = drop_first and seed % 16 == 0 and facts  # sim-v1.1: the attempt is the seed's low 4 bits
        if draft:
            facts = facts[1:]
        h = hashlib.sha256(prompt.encode()).hexdigest()[:8]
        body = (f"Quick note ({h}){' (draft)' if draft else ''}.\n" + "\n".join(f"Noting: {f}" for f in facts)
                + "\nThanks")
        return {"text": body, "usage": {}}
    return chat


class FakeConveyance:
    """Render-time conveyance reader (D4) stub: a draft that left out a fact does not convey it."""

    def __init__(self):
        self.calls = []

    def conveys(self, subject, body, key, intended, decoys=()):
        ok = "(draft)" not in body
        self.calls.append(key)
        return {"ok": ok, "missing": [] if ok else [intended[0][0]], "picked": [], "decoy_picks": [],
                "other_facts": [], "parsed": True}


def run(tmp, deferred: bool, chat, conveyance=None):
    spec = load_spec(SCEN)
    w = LLMWriter("http://fake", chat=chat, seed=0)
    res = build(spec, seed=1, days=6, **({} if deferred else {"writer": w}))
    res.sim.conveyance_reader = conveyance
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
    conv = FakeConveyance()
    _, _, _, st = run(tmp_path / "d", True, fake_chat(drop_first=True), conveyance=conv)
    assert conv.calls
    assert st["llm_attempts"] > st["committed"] + st["fallback"]  # some messages needed a second attempt
    md = [json.loads(l) for l in (tmp_path / "d" / "answer_key" / "messages.jsonl").open()]
    assert any(m["writer"] == "llm" for m in md)
    assert not any("(draft)" in m["body"] for m in md)  # no committed email leaves out a recorded claim
    assert not any("[#" in m["body"] for m in md)  # D1: no tags anywhere


def test_email_text_has_no_tags_and_carries_the_record(tmp_path):
    md, _, _, _ = run(tmp_path / "s", False, fake_chat())
    rows = [json.loads(l) for l in md.splitlines()]
    assert rows and not any("[#" in r["body"] or "[?" in r["body"] for r in rows)
    assert all(r["meta"]["claims"] == r["intended_claims"] for r in rows)
