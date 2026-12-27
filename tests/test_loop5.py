"""Loop 5: undecoded BPE symbols fail the well-formedness gate (H13); personal news comes from the person's own life
and reply acts are described, not named by a label word (S9)."""

from __future__ import annotations

import re
from types import SimpleNamespace

from simulator.engine.life import PERSONAL_PLANS, AgentRuntime
from simulator.epistemics import wellformed as WF
from simulator.evaluation.writer_grid import sim_prompt
from simulator.society import workload as WL


def test_bpe_space_and_newline_markers_fail():
    for text in ("GotĠit.", "Received,ĠthankĠyou.", "HiĠHugh,ĠAreyoufree?", "Done.ĊThanks"):
        r = WF.check(text)
        assert not r["ok"] and "bpe" in r["reasons"], text
        assert r["bpe_markers"] >= 1


def test_ordinary_text_has_no_bpe_reason():
    r = WF.check("Got it, thanks. I'll send the confirm over by Tuesday afternoon.")
    assert r["ok"] and r["bpe_markers"] == 0


def _plans(agent_id: str, seed: int = 7) -> list[str]:
    stub = SimpleNamespace(sim=SimpleNamespace(run_seed=seed), id=agent_id, _plans=None)
    return AgentRuntime._own_plans(stub)


def test_own_plans_are_per_person_stable_and_from_the_catalog():
    cat = WL.catalog()["life"]["plans"]
    a1, a2 = _plans("alice"), _plans("alice")
    assert a1 == a2 and len(a1) == cat["per_person"] == len(PERSONAL_PLANS)
    assert all("{" not in p for p in a1)
    people = [_plans(f"p{i}") for i in range(50)]
    assert len({tuple(p) for p in people}) == 50  # no two people share a plan list
    flat = [p for ps in people for p in ps]
    assert len(set(flat)) > 3 * len(PERSONAL_PLANS)  # the world's news is no longer six sentences


def test_child_plans_only_for_people_with_children():
    plans = WL.catalog()["life"]["plans"]
    full = lambda t: re.compile("^" + re.escape(t).replace(r"\{day\}", r"\w+").replace(r"\{part\}", r"\w+") + "$")  # noqa: E731
    child = [full(t) for t in plans["children"] + plans["under6"]]
    seen_kids = seen_none = 0
    for i in range(80):
        aid = f"q{i}"
        roles = WL.life_roles(SimpleNamespace(run_seed=7), aid)
        if roles["children"]:
            seen_kids += 1
        else:
            seen_none += 1
            assert not any(c.match(p) for p in _plans(aid) for c in child), aid
    assert seen_kids and seen_none


def test_no_template_kwargs_under_the_mistral_tokenizer(monkeypatch):
    import json
    import urllib.request

    from simulator.evaluation import llm_json, writer_grid
    sent = []

    class R:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                               "usage": {}}).encode()

    def fake(req, timeout=0):
        sent.append(json.loads(req.data))
        return R(req.data)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    for mode, expect in (("auto", True), ("mistral", False)):
        monkeypatch.setenv("PKG_TOKENIZER_MODE", mode)
        sent.clear()
        writer_grid.chat("http://x", "m", "p", 10, 0, no_think=True)
        llm_json.chat_json("p", {"type": "object"}, url="http://x", no_think=True)
        assert all(("chat_template_kwargs" in b) == expect for b in sent) and len(sent) == 2, mode


def test_reply_acts_are_described_not_named():
    for act in ("acknowledge", "accept"):
        p = sim_prompt("reply", act, "Dana Whitfield", ["Marcus Lee"], [])
        assert f"'{act}'" not in p and "replies briefly" in p
    assert "its main speech act is 'question'" in sim_prompt("new", "question", "Dana Whitfield", ["Marcus Lee"], [])
