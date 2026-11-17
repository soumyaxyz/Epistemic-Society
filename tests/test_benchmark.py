"""Downstream benchmark: who knew what, when (simulator/benchmark)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from simulator.benchmark.answer_key import AnswerKey
from simulator.benchmark.baselines import mentions_in, run_baselines
from simulator.benchmark.llm import parse_answer, run
from simulator.benchmark.score import score
from simulator.benchmark.tasks import BACKGROUND, LABELS, Generator, build_view, gold_label
from simulator.generate import main as generate
from simulator.slots.reader import claim_sentence, distort_text

SCEN = Path(__file__).resolve().parents[1] / "simulator/scenario/scenarios"


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench") / "oil"
    generate([str(SCEN / "gulfstar_2026_staffed.yaml"), "--seed", "2", "--days", "10", "--out", str(out),
              "--reader", "noisy", "--p-misread", "0.1", "--no-index"])
    return out


@pytest.fixture(scope="module")
def ak(corpus):
    return AnswerKey(corpus)


@pytest.fixture(scope="module")
def items(ak):
    g = Generator(ak, "oil", seed=0, budget_tokens=6000)
    return g.generate()


def test_noisy_reader_misreads_into_natural_language(corpus, ak):
    # D3: a distorted reading is an ordinary proposition the reader holds; it is identified post hoc by its
    # provenance (it originated at a reading event), never by a stored misreading label
    mis = [c for c in ak.claims.values() if c.from_reading]
    assert mis
    assert all(c.kind != "misreading" for c in mis)
    assert all("(as understood)" not in c.content and "[" not in c.content for c in mis)
    assert all(c.true_at(c.t_from) is False for c in mis)


def test_distort_text_and_claim_sentence():
    rng = random.Random(0)
    assert distort_text("Gulfstar hedged 40% of purchases", rng) != "Gulfstar hedged 40% of purchases"
    assert distort_text("The report is ready", rng) == "The report is not ready"
    assert distort_text("The report is not ready", rng) == "The report is ready"
    body = "Hi Tom,\n\nFYI:\nThe board meets on February 4 [#F-BOARD-DATE]\n\n> quoted [#X]\n"
    assert claim_sentence(body, "F-BOARD-DATE") == "The board meets on February 4"
    assert claim_sentence(body, "X") is None  # quoted text is not read


def test_items_cover_every_stratum_and_label(items):
    strata = {i["stratum"] for i in items}
    assert {"known_visible", "true_unacquired", "false_acquired", "background_only", "unread_change"} <= strata
    assert {i["label"] for i in items} == set(LABELS)
    assert len({i["item_id"] for i in items}) == len(items)
    assert len({(i["observer"], i["target"], i["claim_id"]) for i in items}) == len(items)


def test_gold_labels_agree_with_the_answer_key(items):
    for i in items:
        if i["label"] == "KNEW":
            assert i["truth_acquired"] and i["gold_path"]
        elif i["label"] == "DID_NOT_KNOW":
            assert not i["truth_acquired"] and i["gold_path"]
        else:
            assert i["gold_path"] == []
        ids = {f"m{k + 1:03d}" for k in range(i["n_view"])}
        assert set(i["gold_path"]) <= ids
        assert i["target"] != i["observer"]


def test_strata_definitions(items, ak):
    from datetime import datetime
    for i in items:
        t = datetime.fromisoformat(i["t"])
        if i["stratum"] == "true_unacquired":
            assert i["world_true_at_t"] and not i["truth_acquired"]
        elif i["stratum"] == "false_acquired":
            assert not i["world_true_at_t"] and i["truth_acquired"]
        elif i["stratum"] == "background_only":
            assert i["truth_acquired"] and set(i["acq_channels_by_t"]) <= BACKGROUND
            assert i["label"] == "UNDETERMINABLE_FROM_VIEW"
        elif i["stratum"] == "unread_change":
            assert not i["truth_acquired"]
            # the observer can see a delivery of the fact to the target
            assert any(i["target"] in (*ak.messages[m].to, *ak.messages[m].cc)
                       and i["claim_id"] in ak.messages[m].own_asserted() for m in i["view_message_ids"])
        elif i["stratum"] == "known_visible":
            assert i["label"] == "KNEW" and i["world_true_at_t"]
        assert all(ak.messages[m].time <= t for m in i["view_message_ids"])


def test_prompt_states_the_fact_in_language_never_ids_or_tags(items):
    for i in items:
        p = i["prompt"]
        assert "[#" not in p and "[?" not in p
        assert i["claim_id"] not in p
        assert i["statement"].rstrip(".") in p


def test_view_truncation_keeps_the_most_recent_messages_within_budget(ak):
    o = ak.tracked[0]
    t = ak.end
    v = build_view(ak, o, t, budget_tokens=3000)
    full = ak.mailbox(o, t)
    assert v.est_tokens <= 3000 and 0 < len(v.msgs) < len(full)
    assert [m.message_id for m in v.msgs] == [m.message_id for m in full[-len(v.msgs):]]
    assert v.text.startswith("[m001]")


def test_gold_is_undeterminable_when_the_witness_is_truncated_away(items, ak):
    it = next(i for i in items if i["label"] == "KNEW")
    from datetime import datetime
    t = datetime.fromisoformat(it["t"])
    tiny = build_view(ak, it["observer"], t, budget_tokens=60)
    g = gold_label(ak, tiny, it["target"], it["claim_id"])
    full = build_view(ak, it["observer"], t, budget_tokens=6000)
    assert gold_label(ak, full, it["target"], it["claim_id"]).label == "KNEW"
    if not any(m in [x.message_id for x in tiny.msgs] for m in it["gold_path_message_ids"]):
        assert g.label == "UNDETERMINABLE_FROM_VIEW"


def test_scorer_perfect_and_world_truth_baseline(items, ak):
    perfect = {i["item_id"]: {"label": i["label"], "path": i["gold_path"]} for i in items}
    s = score(items, perfect)
    assert s["accuracy"] == 1.0 and s["macro_f1"] == 1.0
    assert s["path"]["precision"] == 1.0 and s["path"]["recall_any_witness"] == 1.0
    assert s["abstention"]["precision"] == 1.0 and s["abstention"]["recall"] == 1.0
    assert s["world_truth_confusion"] == 0.0
    base = run_baselines(items, {"oil": ak})
    wt = score(items, {p["item_id"]: p for p in base["world_truth"]})
    assert wt["world_truth_confusion"] == 1.0
    assert wt["strata"]["false_acquired"]["pred_DID_NOT_KNOW_rate"] == 1.0
    men = score(items, {p["item_id"]: p for p in base["mentions"]})
    assert men["strata"]["known_visible"]["accuracy"] == 1.0  # rule mode: the fact text is in the witness
    assert men["strata"]["unread_change"]["pred_KNEW_rate"] == 1.0  # delivered => "knew"
    assert score(items, {})["invalid_rate"] == 1.0


def test_mentions_matching():
    assert mentions_in("The board meets on February 4.", "FYI: the board meets on February 4\nBest")
    assert mentions_in("Gulfstar hedged 40% of first-quarter crude purchases",
                       "we hedged 40% of first quarter crude purchases at Gulfstar")
    assert not mentions_in("The board meets on February 4", "Lunch on Friday?")


def test_parse_answer_and_stubbed_run(items):
    assert parse_answer('{"label": "KNEW", "path": ["m003"], "rationale": "x"}')["label"] == "KNEW"
    assert parse_answer('thinking... {"label": "undeterminable", "path": []}')["label"] == "UNDETERMINABLE_FROM_VIEW"
    assert parse_answer("```json\n{\"label\": \"DID_NOT_KNOW\", \"path\": \"m001, m002\"}\n```")["path"] == ["m001",
                                                                                                         "m002"]
    assert parse_answer("Answer: DID_NOT_KNOW")["parsed"] == "token"
    assert parse_answer("no idea")["label"] == "INVALID"
    seen = []

    def stub(prompt):
        seen.append(prompt)
        return {"text": json.dumps({"label": "UNDETERMINABLE_FROM_VIEW", "path": []})}

    preds = run(items[:5], stub, workers=2)
    assert len(preds) == 5 and len(seen) == 5 and all(p["label"] == "UNDETERMINABLE_FROM_VIEW" for p in preds)
    again = run(items[:5], stub, workers=2, done={p["item_id"]: p for p in preds})
    assert len(again) == 5 and len(seen) == 5  # resume skips finished items
