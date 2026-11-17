"""Live-LLM corpus evaluation (simulator/evaluation/live_run) on a stubbed LLM writer and reader."""

from __future__ import annotations

import json
import re
from pathlib import Path

from simulator.evaluation.live_run import prepare, score
from simulator.scenario.loader import build, load_spec
from simulator.slots.reader import LLMReader
from simulator.slots.writer import LLMWriter
from simulator.tracking.corpus import write_corpus

SCEN = Path(__file__).resolve().parents[1] / "simulator/scenario/scenarios"
FIX = Path(__file__).resolve().parent / "fixtures"


def wchat(url, model, prompt, max_tokens, seed, *a, **k):
    facts = [ln[2:] for ln in prompt.splitlines() if ln.startswith("- ")]
    return {"text": "Hi,\n" + "\n".join(facts) + "\nThanks"}


def rchat(url, model, prompt, max_tokens, seed, *a, **k):
    labels = re.findall(r"^(S\d+)\. ", prompt, re.M)
    return {"text": json.dumps({"speech_act": "inform", "stated": labels[:1], "other_facts": ["a stray fact"]
                                if "Hi," in prompt and len(labels) > 1 else []})}


def test_live_run_prepare_and_score(tmp_path):
    w, r = LLMWriter("http://stub", chat=wchat), LLMReader("http://stub", chat=rchat)
    res = build(load_spec(FIX / "dmv.yaml"), seed=1, days=3, writer=w, reader=r)
    res.sim.run(until=res.end)
    out = tmp_path / "c"
    write_corpus(res, out)
    with (out / "answer_key/llm_calls.jsonl").open("w") as f:
        for row in (*w.calls, *r.calls):
            f.write(json.dumps(row, default=str) + "\n")
    jin = tmp_path / "judge_in.jsonl"
    n = prepare(out, jin)["prepared"]
    rows = [json.loads(l) for l in jin.open()]
    assert n == len(rows) > 0
    assert all("[#" not in x["email"] and x["claims"] for x in rows)
    jout = tmp_path / "judge_out.jsonl"
    with jout.open("w") as f:
        for i, x in enumerate(rows):
            unauth = [{"text": "new fact", "kind": "fact"}] if i % 2 else []
            f.write(json.dumps({**{k: x[k] for k in ("message_id", "act_id", "speech_act", "n_asserted", "warmup")},
                                "n_claims": len(x["claims"]), "stated_ids": list(range(1, len(x["claims"]) + 1)),
                                "unauthorized": unauth, "entities": [], "flagged_entities": [], "error": None}) + "\n")
    m = score(out, jout)
    g = m["gate"]
    assert sum(g["outcomes"].values()) == g["email_acts"] > 0
    assert g["structured_uar"]["unsupported"] == 0
    assert m["natural_language"]["coverage"] == 1.0
    assert 0.4 < m["natural_language"]["emails_with_unauthorized_fact"] < 0.6
    rc = m["reception"]
    assert rc["reads"] > 0 and 0 <= rc["missed_rate"] <= 1 and rc["parse_rate"] == 1.0
    u = m["utility"]
    assert 0 < u["delivered_in_text"] <= 1 and 0 <= u["end_to_end"] <= u["delivered_in_text"]
