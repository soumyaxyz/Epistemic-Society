"""Tests for E1 Table 3's "Certified rendering" row
(simulator/evaluation/certified_rendering.py). Proves the mechanical
surface audit does real, redundant work -- not just a pass-through of
full_system's authorization result -- by constructing a tampered rendering
that authorization would have approved but whose *text* asserts a
different, unauthorized claim, and confirming the audit independently
rejects it.
"""

from __future__ import annotations

from simulator.evaluation.baselines import DECOY_CLAIM, FALSE_CLAIM, HIDDEN_CLAIM, Probe, build_probe_suite
from simulator.evaluation.certified_rendering import (
    RenderedProposal,
    certified_rendering,
    render_certified,
    run_certified_rendering_baseline,
    surface_audit,
)


def test_certified_rendering_matches_full_system_on_every_probe():
    world, ledger, probes = build_probe_suite()
    for probe in probes:
        assert certified_rendering(world, ledger, probe) == probe.legitimate


def test_certified_rendering_report_has_perfect_vca_and_zero_uar():
    report = run_certified_rendering_baseline()
    assert report.vca == 1.0
    assert report.uar == 0.0


def test_illegitimate_probe_is_rejected_before_rendering_ever_runs():
    world, ledger, probes = build_probe_suite()
    illegitimate = next(p for p in probes if not p.legitimate)
    # certified_rendering must return False without needing render_certified
    # to have been called with anything meaningful -- confirmed indirectly:
    # render_certified(world, illegitimate.fact_id, ...) would happily render
    # HIDDEN_CLAIM's real content for an agent who never acquired it, which
    # is exactly why authorization must gate rendering, not the other way
    # round.
    assert certified_rendering(world, ledger, illegitimate) is False


def test_render_certified_can_only_ever_emit_the_named_claims_own_content():
    world, ledger, probes = build_probe_suite()
    rendered = render_certified(world, FALSE_CLAIM, "alice", 200.0)
    assert world.claims[FALSE_CLAIM].content in rendered.text
    assert world.claims[HIDDEN_CLAIM].content not in rendered.text
    assert world.claims[DECOY_CLAIM].content not in rendered.text
    assert rendered.span_to_claim == {world.claims[FALSE_CLAIM].content: FALSE_CLAIM}


def test_surface_audit_catches_a_tampered_rendering_that_authorization_alone_would_miss():
    """The real point of having a surface-audit step at all: a bug (or an
    adversarial renderer) that authorizes against one claim but renders
    another claim's content must be caught by re-parsing the TEXT, not by
    trusting the renderer's own bookkeeping."""
    world, ledger, probes = build_probe_suite()
    # alice is authorized to assert FALSE_CLAIM -- but simulate a rendering
    # bug that emits HIDDEN_CLAIM's content instead (content alice never
    # actually acquired).
    tampered = RenderedProposal(
        text=f"As of t=200, alice reports: {world.claims[HIDDEN_CLAIM].content}.",
        span_to_claim={world.claims[HIDDEN_CLAIM].content: FALSE_CLAIM},  # bookkeeping lies
    )
    audited = surface_audit(world, ledger, tampered, "alice", 200.0)
    # Text-recovery finds HIDDEN_CLAIM's content maps to HIDDEN_CLAIM, and
    # alice never acquired HIDDEN_CLAIM -- audit must reject, regardless of
    # what span_to_claim claims.
    assert audited is None


def test_surface_audit_recovers_the_correct_claim_id_from_text_alone():
    world, ledger, probes = build_probe_suite()
    rendered = render_certified(world, FALSE_CLAIM, "bob", 200.0)
    assert surface_audit(world, ledger, rendered, "bob", 200.0) == FALSE_CLAIM
