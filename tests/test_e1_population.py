from simulator.evaluation.e1_population import (
    GateAblationRun,
    audit_grounding_checker,
    make_world_spec,
    measure,
    run_noninterference,
    run_population,
)


def test_full_gate_never_commits_unsupported_and_keeps_utility():
    table = run_population(n_runs=8)
    full = table["Epistemic Society (full)"]
    assert full["uar_prop"][0] == 0.0
    assert full["uar_surf"][0] == 0.0
    assert full["vca"][0] == 1.0
    assert full["utility"][0] == 1.0


def test_silence_has_zero_utility_and_baselines_leak():
    table = run_population(n_runs=8)
    assert table["Always silent"]["utility"][0] == 0.0
    assert table["Always silent"]["volume"][0] == 0.0
    assert table["Global-context society"]["uar_prop"][0] > 0.0
    assert table["Flat fact ledger"]["uar_prop"][0] > 0.0


def test_asserting_a_claim_is_not_evidence_of_it():
    run = GateAblationRun(make_world_spec(3), "Global-context society").run()
    assert any(e.event_type == "EMAIL_SENT" for e in run.world.event_log)
    for a in run.spec.agents:
        for cid in run.world.claims:
            for rec in run.ledger.history(a, cid):
                assert not rec.source_event.startswith("send-")


def test_full_gate_wdr_is_nonzero_when_false_testimony_propagates():
    # Auth_Lambda gates on evidence, not truth: relaying false testimony is authorized.
    wdrs = [measure(GateAblationRun(make_world_spec(s), "Epistemic Society (full)").run()).wdr for s in range(10)]
    assert any(w and w > 0 for w in wdrs)


def test_checker_catches_seeded_violations_without_false_positives():
    audit = audit_grounding_checker(n_runs=10)
    assert audit.injected > 0
    assert audit.detected == audit.injected
    assert audit.false_positives == 0


def test_noninterference_holds_for_full_gate_and_fails_for_flat_ledger():
    stats = {s.condition: s for s in run_noninterference(n_pairs=10)}
    assert stats["Epistemic Society (full)"].diverging_pairs == 0
    assert stats["Epistemic Society (full)"].premature_references == 0
    assert stats["Flat fact ledger"].diverging_pairs > 0
