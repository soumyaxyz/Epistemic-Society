import random

from simulator.evaluation.counterfactual import (
    FULL,
    INTERVENTIONS,
    choose_intervention,
    evaluate_pair,
    run_counterfactual_suite,
)
from simulator.evaluation.e1_population import GateAblationRun, make_world_spec


def test_paired_runs_agree_before_the_intervention():
    for r in range(12):
        spec = make_world_spec(300 + r)
        factual = GateAblationRun(spec, FULL).run()
        iv = choose_intervention(factual, random.Random(r), INTERVENTIONS[r % 3])
        assert iv is not None
        assert evaluate_pair(spec, iv, factual).pre_mismatches == 0


def test_provenance_predictor_beats_temporal_baseline():
    out = run_counterfactual_suite(n_pairs=24)
    assert out["pre_intervention_mismatches"] == 0
    assert out["descendant_f1"]["full"][0] > out["descendant_f1"]["temporal"][0]
    assert out["knowledge_loss_f1"]["provenance"][0] >= out["knowledge_loss_f1"]["single_parent"][0]


def test_retracting_one_of_two_sources_keeps_corroborated_knowledge():
    # A corroborated claim's second discoverer keeps it alive when the first is retracted.
    for seed in range(200):
        spec = make_world_spec(seed)
        corr = [c for c, v in spec.claims.items() if v["kind"] == "corroborated"]
        if not corr:
            continue
        cid = corr[0]
        (a0, _), (a1, _) = spec.claims[cid]["discoverers"]
        if a0 == a1:
            continue
        factual = GateAblationRun(spec, FULL).run()
        cf = GateAblationRun(spec, FULL, removed_discoveries=frozenset({f"discover-{cid}-0"})).run()
        assert cf.ledger.knows(a1, cid, 1e9)
        assert factual.ledger.knows(a0, cid, 1e9)
        return
    raise AssertionError("no corroborated claim with distinct discoverers found")
