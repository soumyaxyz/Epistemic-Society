"""Sealed protocol, soft reporting: cross-fitted drift scores and the descriptive diagnosis (no margin)."""

from __future__ import annotations

import random

import numpy as np

from simulator.evaluation import sealed_e2e as E
from simulator.evaluation.soft_report import soft_metrics


def test_no_margin_left_in_the_protocol():
    assert not hasattr(E, "DELTA")
    src = open(E.__file__, encoding="utf-8").read()
    assert "equivalent" not in src and "TOST" not in src


def test_crossfit_scores_cover_every_auditor_and_separate_a_real_difference():
    rng = random.Random(0)
    n = 120
    y = np.array([0] * n + [1] * n)
    groups = [f"g{i % 30}" for i in range(2 * n)]
    Xs = np.vstack([np.random.default_rng(0).normal(0, 1, (n, 4)), np.random.default_rng(1).normal(1.5, 1, (n, 4))])
    Xt = np.random.default_rng(2).normal(0, 1, (2 * n, 5))
    words = ["deal", "price", "gas", "power", "the", "a", "we", "please"]
    texts = [" ".join(rng.choice(words) for _ in range(20)) + ("" if i < n else " !!") for i in range(2 * n)]
    sc = E.crossfit_scores(Xs, Xt, texts, y, groups)
    assert set(sc) == set(E.AUDITORS)
    m = {a: soft_metrics(y, sc[a], groups, n_boot=50)["auroc"] for a in E.AUDITORS}
    assert m["structure_gbt"] > 0.8 and m["structure_logreg"] > 0.8 and m["combined"] > 0.8
    assert m["text_masked"] > 0.8  # the "!!" style marker survives the mask
    assert abs(m["style"] - 0.5) < 0.2


def test_diagnosis_ranks_by_excess_over_drift():
    def mk(d):
        return {"delta": d, "delta_ci95": [d - 0.05, d + 0.05]}
    units = {"mailbox": {"auditors": {"text": mk(0.9), "structure_gbt": mk(0.6)},
                         "hybrids": {"real_structure_generated_text": {"text": mk(0.85)},
                                     "generated_structure_real_text": {"structure_gbt": mk(0.5)}}}}
    drift = {"mailbox": {"auditors": {"text": mk(0.1), "structure_gbt": mk(0.55)}}}
    d = E.diagnose(units, drift)["mailbox"]
    assert d["ranked_by_excess"] == ["text", "structure_gbt"]
    assert abs(d["by_auditor"]["structure_gbt"]["excess_over_drift"] - 0.05) < 1e-9
    assert d["language_tell"]["text"] == 0.85
