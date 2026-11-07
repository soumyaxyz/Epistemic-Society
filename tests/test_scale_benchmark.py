from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.provenance import KnowledgeRecord
from simulator.evaluation.scale_benchmark import one_run


def test_ledger_index_keeps_earliest_acquisition_under_out_of_order_observe():
    ledger = KnowledgeLedger()
    ledger.observe(KnowledgeRecord("a", "F1", 50.0, "e2"))
    ledger.observe(KnowledgeRecord("a", "F1", 10.0, "e1"))
    assert not ledger.knows("a", "F1", 9.0)
    assert ledger.knows("a", "F1", 10.0)
    assert ledger.provenance("a", "F1").source_event == "e1"
    assert not ledger.knows("b", "F1", 100.0)


def test_one_year_run_at_n10_is_grounded():
    row = one_run(10, 1)
    assert row["simulated_days"] == 365
    assert row["events"] > 0 and row["messages"] > 0
    assert row["uar"] == 0.0
    assert row["llm_calls_per_day"] is None  # rule-based policy: not measured, not zero-filled
