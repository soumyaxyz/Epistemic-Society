"""Tests for simulator/evaluation/equivalence_power_analysis.py (PLAN.md's
"locked run-count/δ/ε/u_min in Experimental Setup", item 4 of the user's
2026-09-07 4-item plan via Laptop-ES).
"""

from __future__ import annotations

from simulator.evaluation.equivalence_power_analysis import (
    E8_SCALE_GRID,
    auc_null_se,
    clopper_pearson_upper_bound,
    min_detectable_auroc_margin,
    min_detectable_delta_margin,
    recommend_locked_parameters,
    required_n_for_delta_margin,
)


def test_auc_null_se_matches_known_closed_form():
    # SE0 = sqrt((n1+n2+1)/(12*n1*n2)) -- hand-computed for n1=n2=10.
    se = auc_null_se(10, 10)
    expected = ((10 + 10 + 1) / (12.0 * 10 * 10)) ** 0.5
    assert abs(se - expected) < 1e-12


def test_auc_null_se_shrinks_as_sample_size_grows():
    assert auc_null_se(1000, 1000) < auc_null_se(10, 10)


def test_min_detectable_delta_margin_is_double_the_auroc_margin():
    auroc_margin = min_detectable_auroc_margin(60, 14)
    delta_margin = min_detectable_delta_margin(60, 14)
    assert abs(delta_margin - 2 * auroc_margin) < 1e-12


def test_min_detectable_margin_shrinks_with_more_samples():
    small = min_detectable_delta_margin(60, 6)
    large = min_detectable_delta_margin(60, 60)
    assert large < small


def test_required_n_for_delta_margin_is_self_consistent():
    """Solving for n at a target margin, then recomputing the margin at
    that n, should land at or tighter than the target -- proves the
    closed-form inversion actually inverts the forward formula."""
    target = 0.10
    n_synth = required_n_for_delta_margin(target, ratio=1.0)
    achieved = min_detectable_delta_margin(n_synth, n_synth)
    assert achieved <= target + 1e-6


def test_required_n_increases_for_a_tighter_target_margin():
    loose = required_n_for_delta_margin(0.20)
    tight = required_n_for_delta_margin(0.05)
    assert tight > loose


def test_clopper_pearson_zero_events_matches_rule_of_three_family_formula():
    eps = clopper_pearson_upper_bound(100, k=0, confidence=0.95)
    assert abs(eps - (1 - 0.05 ** (1 / 100))) < 1e-12


def test_clopper_pearson_shrinks_with_more_trials():
    assert clopper_pearson_upper_bound(1000, k=0) < clopper_pearson_upper_bound(10, k=0)


def test_clopper_pearson_with_observed_violations_exceeds_zero_violations_bound():
    zero = clopper_pearson_upper_bound(100, k=0)
    one = clopper_pearson_upper_bound(100, k=1)
    assert one > zero


def test_recommend_locked_parameters_picks_run_count_from_e8_grid():
    params = recommend_locked_parameters()
    assert params.run_count_n in E8_SCALE_GRID


def test_recommend_locked_parameters_projects_delta_to_the_locked_run_count_not_current_scale():
    """The headline point of this module: delta must be computed at the
    LOCKED run-count's projected sample size, not at today's tiny
    reduced-scale numbers -- otherwise the "locked" margin would be the
    unusably loose ~0.6 current-sample value, defeating the point."""
    params = recommend_locked_parameters()
    current_scale_margin = max(min_detectable_delta_margin(60, 14), min_detectable_delta_margin(60, 6))
    assert params.delta_margin < current_scale_margin
    assert params.delta_margin < 0.2  # the locked margin itself must be a usable, substantively small number
    assert "HEADLINE FINDING" in params.rationale  # the loose current-scale number is disclosed, not hidden


def test_recommend_locked_parameters_rationale_mentions_all_four_values():
    params = recommend_locked_parameters()
    assert str(params.run_count_n) in params.rationale
    assert "delta" in params.rationale.lower() or "δ" in params.rationale
    assert "epsilon" in params.rationale.lower() or "ε" in params.rationale
    assert "u_min" in params.rationale
