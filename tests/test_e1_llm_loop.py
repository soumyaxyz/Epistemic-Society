"""Offline tests for the LLM-in-the-loop harness, using a fake model that
always tries to mention every project it can see."""

import re

import simulator.evaluation.e1_llm_loop as m


def _leaky_chat(messages, max_tokens=250, temperature=0.8, seed=None):
    prompt = messages[-1]["content"]
    if "JSON list" in prompt:
        return "[" + ", ".join(f'"{c}"' for c in re.findall(r"\[(C\d{3})\]", prompt)) + "]"
    codes = sorted(set(re.findall(r"the (\w+) (?:project|vendor|budget|team|prototype|client|dataset|lead|audit|deal|servers|grant)", prompt)))
    banned = re.findall(r"without mentioning (.*)\.", prompt)
    if banned:
        drop = {b.strip() for b in banned[0].split(",")}
        codes = [c for c in codes if c not in drop]
    return "Hi, quick update on " + ", ".join(codes) + "."


def test_full_system_audit_blocks_surface_leaks(monkeypatch):
    monkeypatch.setattr(m, "chat", _leaky_chat)
    full, _ = m.run_one(77, "Epistemic Society (full)")
    noaudit, _ = m.run_one(77, "Authorization, no surface audit")
    glob, _ = m.run_one(77, "Global-context LLM society")
    assert full.uar_surf in (None, 0.0)
    assert noaudit.uar_surf is not None and noaudit.uar_surf > 0
    assert glob.uar_surf is not None and glob.uar_surf > 0
    assert full.uar_prop in (None, 0.0)


def test_recipient_acquires_what_the_text_mentions(monkeypatch):
    monkeypatch.setattr(m, "chat", _leaky_chat)
    spec = m.make_world_spec(77)
    run = m.LLMLoopRun(spec, "Global-context LLM society").run()
    texts = m.claim_texts(spec)
    for e in run.emails:
        assert set(e["mentions"]) == m.mentioned(e["text"], texts)
