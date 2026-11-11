"""score_conveyance: post-hoc reader scoring of writer-grid outputs (fake reader, no server)."""
import json
import re
import sys

from simulator.evaluation import score_conveyance as SC
from simulator.evaluation import writer_grid as WG


def test_scores_recall_decoys_and_empty(tmp_path, monkeypatch):
    claims = tmp_path / "claims.jsonl"
    claims.write_text("\n".join(json.dumps(r) for r in [
        {"skeleton_id": "a", "claims": [{"text": "the pipeline closes Friday", "act": "inform"},
                                        {"text": "can you confirm?", "act": "question"}]},
        {"skeleton_id": "b", "claims": [{"text": "budget rose to 4 million", "act": "inform"}]},
        {"skeleton_id": "c", "claims": [{"text": "the audit starts Monday", "act": "inform"}]}]) + "\n")
    grid = tmp_path / "m.jsonl"
    grid.write_text("\n".join(json.dumps(r) for r in [
        {"model": "m", "arm": "base", "content": "sim", "skeleton_id": "a", "subject": "Pipeline",
         "text": "Hi, the pipeline closes Friday. Can you confirm?"},
        {"model": "m", "arm": "base", "content": "sim", "skeleton_id": "b", "text": ""}]) + "\n")

    def fake_chat(url, model, prompt, max_tokens, seed, no_think=False, temperature=0.8, **kw):
        # pick every listed statement whose words all occur in the email body
        body = prompt.lower()
        stated = [f"S{n}" for n, t in re.findall(r"S(\d+)\. (.+)", prompt)
                  if "pipeline" in t and "pipeline closes friday" in body]
        return {"text": json.dumps({"stated": stated, "other_facts": [], "act": "inform"})}

    monkeypatch.setattr(WG, "chat", fake_chat)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--grid", str(grid), "--claims-file", str(claims),
                                      "--reader-label", "fake", "--out", str(out), "--workers", "2"])
    SC.main()
    s = json.loads((out / "summary.by_fake.json").read_text())["m|base"]
    assert s["n"] == 2
    assert s["conveyed"] == 0.5          # email a conveys its one fact; empty email b conveys nothing
    assert s["fact_recall"] == 0.5
    assert s["decoy_rate"] == 0.0
    assert s["parse_fail"] == 0.0
