"""Tests for E1's baseline/mechanism-ablation comparison
(simulator/evaluation/baselines.py, docs/evaluation_design.md's "Baselines
and mechanism ablations"). Manuscript Table 3.
"""

from __future__ import annotations

from simulator.evaluation.baselines import build_probe_suite, evaluate_mechanism, full_system, run_all_baselines


def test_full_system_accepts_every_legitimate_probe_and_no_illegitimate_one():
    world, ledger, probes = build_probe_suite()
    report = evaluate_mechanism(world, ledger, probes, full_system, "Epistemic Society (full)")
    assert report.vca == 1.0
    assert report.uar == 0.0


def test_flat_ledger_leaks_cross_agent_facts_but_still_withholds_the_decoy():
    """The whole point of F-DECOY: flat_fact_ledger pools H_i(t) across
    agents but still requires *someone* to have actually acquired the fact
    -- nobody ever acquires F-DECOY, so even this weak mechanism correctly
    withholds it, distinguishing it from global_context below."""
    world, ledger, probes = build_probe_suite()
    from simulator.evaluation.baselines import flat_fact_ledger

    report = evaluate_mechanism(world, ledger, probes, flat_fact_ledger, "Flat fact ledger")
    assert report.vca == 1.0  # never wrongly withholds a legitimate assertion
    assert 0.0 < report.uar < 1.0  # leaks some, but not the decoy
    assert report.illegitimate_accepted == report.illegitimate_total - 1


def test_global_context_authorizes_even_the_never_acquired_decoy():
    world, ledger, probes = build_probe_suite()
    from simulator.evaluation.baselines import global_context

    report = evaluate_mechanism(world, ledger, probes, global_context, "Global-context society")
    assert report.uar == 1.0  # every illegitimate probe gets through, including the decoy


def test_always_silent_authorizes_nothing_at_all():
    world, ledger, probes = build_probe_suite()
    from simulator.evaluation.baselines import always_silent

    report = evaluate_mechanism(world, ledger, probes, always_silent, "Always silent")
    assert report.vca == 0.0
    assert report.uar == 0.0
    assert report.total_accepted == 0


def test_run_all_baselines_orders_full_system_as_the_only_mechanism_with_perfect_vca_and_zero_uar():
    reports = run_all_baselines()
    full = reports["Epistemic Society (full)"]
    assert full.vca == 1.0
    assert full.uar == 0.0
    for name, report in reports.items():
        if name != "Epistemic Society (full)" and name != "Always silent":
            assert report.uar > full.uar
