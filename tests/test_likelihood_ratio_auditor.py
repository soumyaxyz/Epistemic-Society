"""Tests for the white-box likelihood-ratio auditor
(simulator/evaluation/likelihood_ratio_auditor.py, PLAN.md Phase 6 E3/E4,
docs/evaluation_design.md's "Added auditor family: white-box likelihood-
ratio detector"). Covers the n-gram LM itself, the LR score direction, and
the TPR-at-low-FPR metric protocol ported from ~/develop/MIA/fl-privacy-audit.
"""

from __future__ import annotations

import numpy as np

from simulator.evaluation.likelihood_ratio_auditor import (
    NgramLM,
    evaluate_detector,
    lr_score,
    run_lr_audit,
    tokenize,
    tpr_at_fpr,
)

REAL_STYLE = [
    "hi sarah following up on the invoice from last week did the vendor confirm the delivery date",
    "let me know if you need anything else before the meeting on thursday thanks tom",
    "the quarterly report is attached please review before the call tomorrow morning",
] * 8

SYNTH_STYLE = [
    "greetings colleague i am pleased to inform you of the exciting new initiative underway",
    "please be advised that the aforementioned project has been rescheduled accordingly",
    "it is with great enthusiasm that i share this update regarding our collaborative efforts",
] * 8


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("Hello, World! 123") == ["hello", "world", "123"]


def test_ngram_lm_assigns_higher_avg_log_prob_to_its_own_training_style():
    real_lm = NgramLM.fit(REAL_STYLE, n=2, min_count=1)
    synth_lm = NgramLM.fit(SYNTH_STYLE, n=2, min_count=1)

    real_sample = "hi sarah following up on the invoice from last week"
    synth_sample = "greetings colleague i am pleased to inform you"

    assert real_lm.avg_log_prob(real_sample) > synth_lm.avg_log_prob(real_sample)
    assert synth_lm.avg_log_prob(synth_sample) > real_lm.avg_log_prob(synth_sample)


def test_ngram_lm_never_returns_negative_infinity_on_unseen_text():
    lm = NgramLM.fit(REAL_STYLE, n=3, min_count=1)
    score = lm.log_prob("completely unrelated vocabulary never seen anywhere in training xyzzy plugh")
    assert score > float("-inf")
    assert np.isfinite(score)


def test_lr_score_is_positive_for_synthetic_style_text_and_negative_for_real_style():
    real_lm = NgramLM.fit(REAL_STYLE, n=2, min_count=1)
    synth_lm = NgramLM.fit(SYNTH_STYLE, n=2, min_count=1)

    real_sample = "hi sarah following up on the invoice from last week"
    synth_sample = "greetings colleague i am pleased to inform you"

    # higher = more synthetic-like, per this module's own convention
    assert lr_score(synth_sample, synth_lm, real_lm) > 0
    assert lr_score(real_sample, synth_lm, real_lm) < 0


def test_tpr_at_fpr_takes_the_highest_qualifying_point_not_an_interpolation():
    fpr = np.array([0.0, 0.05, 0.2, 1.0])
    tpr = np.array([0.0, 0.4, 0.9, 1.0])
    assert tpr_at_fpr(fpr, tpr, 0.1) == 0.4  # 0.2 exceeds target, so 0.05's TPR is the answer
    assert tpr_at_fpr(fpr, tpr, 0.0) == 0.0


def test_evaluate_detector_raises_when_a_class_is_missing():
    import pytest

    with pytest.raises(ValueError):
        evaluate_detector(np.array([0.1, 0.2, 0.3]), np.array([True, True, True]), "degenerate")


def test_run_lr_audit_separates_two_clearly_distinct_styles():
    lr_result, floor_result = run_lr_audit(REAL_STYLE, SYNTH_STYLE, "test-condition")
    assert lr_result.auc > 0.9
    assert floor_result.n_real == len(REAL_STYLE)
    assert floor_result.n_synthetic == len(SYNTH_STYLE)
