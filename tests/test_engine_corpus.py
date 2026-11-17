"""M5: corpus writer, CLI and manifest."""

from __future__ import annotations

import email
import json
from pathlib import Path

from simulator.generate import main
from simulator.scenario.loader import load

SCEN = Path(__file__).resolve().parents[1] / "simulator/scenario/scenarios"
FIX = Path(__file__).resolve().parent / "fixtures"


def test_cli_writes_mailboxes_answer_key_stats_and_manifest(tmp_path):
    out = tmp_path / "dmv"
    stats = main([str(FIX / "dmv.yaml"), "--seed", "1", "--out", str(out), "--no-index"])
    assert stats["uar"]["unsupported"] == 0
    for a in ("clerk_alice", "resident_carol"):
        assert (out / "mailboxes" / a / "messages.jsonl").exists()
    assert not (out / "mailboxes" / "clerk_bob").exists()  # untracked: no mailbox export
    emls = sorted((out / "mailboxes" / "clerk_alice").rglob("*.eml"))
    assert emls
    msg = email.message_from_bytes(emls[0].read_bytes())
    for h in ("Message-ID", "Date", "From", "To", "Subject"):
        assert msg[h]
    assert "[#" not in msg.get_payload()  # tags stripped in the corpus
    ak = out / "answer_key"
    for f in ("world.json", "events.jsonl", "acts.jsonl", "messages.jsonl", "knowledge.jsonl", "snapshots.jsonl",
              "commitments.jsonl", "missed.json", "provenance.json", "observability.json", "protected.json",
              "audit.jsonl"):
        assert (ak / f).exists(), f
    rows = [json.loads(l) for l in (ak / "messages.jsonl").open()]
    assert all(set(r["extracted_claims"]) <= set(r["intended_claims"]) for r in rows)
    assert all(set(r["evidence"]) == set(r["intended_claims"]) for r in rows)
    obs = json.loads((ak / "observability.json").read_text())
    assert set(obs) == {"clerk_alice", "resident_carol"}
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["kind"] == "generate" and manifest["status"] == "ok"
    assert manifest["config"]["seed"] == 1 and manifest["inputs"]
    assert "author_priors" in manifest["notes"]
    s = json.loads((out / "stats.json").read_text())
    for k in ("tracked_messages_per_day", "reply_rate", "reply_latency_hours", "thread_length", "non_fact_share",
              "uar", "runtime_s"):
        assert k in s


def test_rule_mode_is_exactly_reproducible_from_spec_and_seed(tmp_path):
    a = main([str(FIX / "dmv.yaml"), "--seed", "5", "--out", str(tmp_path / "a"), "--no-index"])
    b = main([str(FIX / "dmv.yaml"), "--seed", "5", "--out", str(tmp_path / "b"), "--no-index"])
    ma = (tmp_path / "a/answer_key/messages.jsonl").read_text()
    mb = (tmp_path / "b/answer_key/messages.jsonl").read_text()
    assert ma == mb and a["emails"] == b["emails"]


def test_tracking_set_only_changes_exports():
    from simulator.scenario.loader import build, load_spec
    spec = load_spec(SCEN / "gulfstar_2026_staffed.yaml")
    r1 = build(spec, seed=3, days=4)
    r1.sim.run(until=r1.end)
    keep = spec["agents"][0]["id"]
    for a in spec["agents"]:
        a["tracked"] = a["id"] == keep
    member = spec["groups"][0]["members"][0]
    member["tracked"] = True
    r2 = build(spec, seed=3, days=4)
    r2.sim.run(until=r2.end)
    assert [m.body for m in r1.sim.messages.values()] == [m.body for m in r2.sim.messages.values()]
    assert sorted(r2.tracked) == sorted([keep, member["id"]])
