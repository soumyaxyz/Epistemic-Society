"""Topic-neutral masking and the soft (MIA-style) realism report."""

from __future__ import annotations

import random

import numpy as np
import pytest

from simulator.evaluation.soft_report import expected_halfwidth, soft_metrics
from simulator.evaluation.topic_mask import mask, masked_text_model, masked_tokens


def test_mask_removes_entities_numbers_dates_urls_and_content_words():
    t = ("Hi Tom,\n\nCould you send me the Transco basis numbers for August 15, 2001? We sold 25,000 MMBtu "
         "at $3.45 to Cascade Ridge Power on 8/14. See http://www.example.com or mail jdoe@cp.example.\n\nThanks,\nAnn")
    m = mask(t)
    for word in ("Tom", "Transco", "basis", "August", "2001", "25,000", "MMBtu", "3.45", "Cascade", "Ridge",
                 "8/14", "example.com", "jdoe", "Ann", "sold", "numbers"):
        assert word not in m, (word, m)
    for tok in ("<NAME>", "<DATE>", "<NUM>", "<MONEY>", "<URL>", "<EMAIL>"):
        assert tok in m, (tok, m)
    # function words, discourse markers, punctuation and layout survive
    for kept in ("Hi", "Could you", "me the", "for", "We", "at", "to", "on", "or", "Thanks", "?", ",", "\n\n"):
        assert kept in m, (kept, m)


def test_modal_may_survives_and_month_may_does_not():
    assert "may" in mask("We may need the confirm.").split()
    assert "<DATE>" in mask("The deal closes May 5.")


def test_topic_swap_gives_the_same_mask():
    a = "Please send the gas storage report to Maria by Friday, thanks.\n-- Ed"
    b = "Please send the oil outage summary to Lucas by Monday, thanks.\n-- Jo"  # same length buckets
    assert mask(a) == mask(b)


def test_style_differences_survive_the_mask():
    a = "hey!! can u send it asap?? thx"
    b = "Dear colleague,\n\nWould you kindly send the document at your earliest convenience?\n\nRegards,\nPat"
    assert mask(a) != mask(b)
    assert "!" in mask(a) and "Dear" in mask(b) and "Regards" in mask(b)


def test_placeholders_and_shapes_are_normalized():
    m = mask("Call <PERSON_1> on <DATE> at <NUMBER>; [Client Name] agreed.")
    assert "<PERSON" not in m and m.count("<NAME>") == 2 and "<DATE>" in m and "<NUM>" in m
    toks = masked_tokens(mask("Okay, the CONTRACT is signed."))
    assert "<WUl>" in toks and "okay" in toks and "," in toks


def test_masked_auditor_ignores_topic_but_sees_style():
    rng = random.Random(0)
    topics = (["gas", "pipeline", "storage", "basis"], ["power", "megawatt", "outage", "grid"])
    def msg(words, style):
        w = rng.sample(words, 2)
        if style == 0:
            return f"Hi,\n\nCan you check the {w[0]} {w[1]} numbers today?\n\nThanks"
        return f"FYI -- {w[0]} {w[1]} numbers attached!! call me"
    # topic split, same style: masked text is identical across classes
    a = [msg(topics[0], 0) for _ in range(60)]
    b = [msg(topics[1], 0) for _ in range(60)]
    assert {mask(x) for x in a} == {mask(x) for x in b}
    # style split, same topics: the masked auditor separates them
    from sklearn.model_selection import cross_val_predict
    c = [msg(topics[i % 2], 0) for i in range(60)]
    d = [msg(topics[i % 2], 1) for i in range(60)]
    y = np.array([0] * 60 + [1] * 60)
    p = cross_val_predict(masked_text_model(), c + d, y, cv=5, method="predict_proba")[:, 1]
    assert soft_metrics(y, p, n_boot=50)["auroc"] > 0.95


def test_soft_metrics_report_shape_and_values():
    rng = np.random.default_rng(0)
    y = np.array([0] * 200 + [1] * 200)
    perfect = soft_metrics(y, y + rng.normal(0, 0.01, 400), n_boot=100)
    assert perfect["auroc"] == pytest.approx(1.0) and perfect["delta"] == pytest.approx(1.0)
    assert perfect["tpr_at_fpr"]["0.01"]["tpr"] == pytest.approx(1.0)
    noise = soft_metrics(y, rng.normal(0, 1, 400), n_boot=200)
    assert abs(noise["delta"]) < 0.2 and noise["delta_ci95"][0] < 0 < noise["delta_ci95"][1]
    assert noise["tpr_at_fpr"]["0.1"]["tpr"] < 0.3
    assert len(noise["roc"]["fpr"]) == len(noise["roc"]["tpr"]) and noise["roc"]["tpr"][-1] == 1.0
    assert "equivalent" not in noise and "margin" not in str(noise)  # soft report: no verdict


def test_cluster_bootstrap_is_wider_than_packet_bootstrap():
    rng = np.random.default_rng(1)
    shift = np.repeat(rng.normal(0, 1, 20), 10)  # 20 clusters of 10 correlated packets per side
    y = np.array([0] * 200 + [1] * 200)
    p = np.concatenate([shift + rng.normal(0, 0.3, 200), np.repeat(rng.normal(0.3, 1, 20), 10)
                        + rng.normal(0, 0.3, 200)])
    cl = [f"r{i // 10}" for i in range(200)] + [f"s{i // 10}" for i in range(200)]
    w_pk = np.diff(soft_metrics(y, p, n_boot=300)["auroc_ci95"])[0]
    m = soft_metrics(y, p, cl, n_boot=300)
    assert m["bootstrap"]["clusters"] == [20, 20]
    assert np.diff(m["auroc_ci95"])[0] > w_pk


def test_expected_halfwidth_planning_numbers():
    hw = expected_halfwidth(400, 400, 0.5)
    assert hw["auroc_halfwidth"] == pytest.approx(0.040, abs=0.002)
    assert hw["delta_halfwidth"] == pytest.approx(0.080, abs=0.004)
    assert expected_halfwidth(400, 400, 0.9)["delta_halfwidth"] < hw["delta_halfwidth"]
