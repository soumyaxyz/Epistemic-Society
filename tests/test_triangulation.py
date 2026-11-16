"""Triangulation harness (simulator/evaluation/triangulation.py) on synthetic packets: side lengths,
frozen-scorer score distributions, loaders' summary merging, the lexicon, the sealed-split guard."""

from __future__ import annotations

import random

import numpy as np
import pytest

from simulator.evaluation import structural as S
from simulator.evaluation import triangulation as T

UNIT = "mailbox"
NF = len(T.FEATURES[UNIT])
F = {f: j for j, f in enumerate(T.FEATURES[UNIT])}
LEX = {"power": "industry", "gas": "industry", "crude": "industry", "cargo": "industry"}
MW = ("power", "gas", "the", "we", "deal")
GW = ("crude", "cargo", "the", "we", "deal")


def packs(n, shift, *, prefix, seed, words):
    rng = np.random.default_rng(seed)
    r = random.Random(seed)
    texts = [" ".join(r.choice(words) for _ in range(25)) for _ in range(n)]
    p = T.Packs(rng.normal(0, 1, (n, NF)) + shift, np.zeros((n, 5)), texts, [f"{prefix}{i % 12}" for i in range(n)])
    return p.with_texts(texts)


def shift(**kw):
    v = np.zeros(NF)
    for k, x in kw.items():
        v[F[k]] = x
    return v


ORG = shift(external_share=2.0, log_distinct_rec=2.0)


def corpora(seed=0):
    # Enron sits near meridian (a small offset on one generic feature); gulfstar differs on organization.
    return {"enron": packs(150, shift(burstiness=0.3), prefix="e", seed=seed + 1, words=MW),
            "meridian_2001": packs(150, 0, prefix="m", seed=seed + 2, words=MW),
            "gulfstar_2026": packs(150, ORG, prefix="g", seed=seed + 3, words=GW)}


@pytest.fixture(scope="module")
def scorer():
    tr = corpora(100)
    model = T.fit_auditor("structure_logreg", tr["meridian_2001"], tr["gulfstar_2026"])
    return T.FrozenScorer("structure_logreg", UNIT, model, {"name": "test", "trained_on": "synthetic"})


@pytest.fixture(scope="module")
def result(scorer):
    return T.analyze(corpora(), UNIT, scorers=[scorer], lexicon=LEX, n_boot=50)


def test_side_lengths_put_enron_next_to_meridian(result):
    s = result["sides"]["structure"]
    e = s["energy"]
    em, eg, mg = (e[k]["value"] for k in ("enron|meridian_2001", "enron|gulfstar_2026", "meridian_2001|gulfstar_2026"))
    assert em < eg and em < mg
    assert e["enron|gulfstar_2026 - enron|meridian_2001"]["value"] > 0
    assert abs(e["enron|gulfstar_2026 - meridian_2001|gulfstar_2026"]["value"]) < 0.5 * mg
    for kind in ("ks_mean", "js_mean"):
        assert s[kind]["enron|meridian_2001"]["interval"] == "basic"
    assert set(s["per_feature"]["enron|meridian_2001"]) == set(T.FEATURES[UNIT])


def test_group_contribution_names_the_differing_group(result):
    g = result["sides"]["structure"]["group_contribution"]["enron|gulfstar_2026"]
    assert g["rank"][0] == "organizational_structure" and "industry" not in g["energy"]
    assert abs(sum(g["share"].values()) - 1) < 1e-9
    t = result["sides"]["text"]["group_contribution"]["enron|gulfstar_2026"]
    assert t["rank"][0] == "industry"


def test_frozen_scorer_scores_each_corpus_independently(result, scorer):
    sc = result["scores"]["structure_logreg:test"]
    pc = sc["per_corpus"]
    assert set(pc) == {"enron", "meridian_2001", "gulfstar_2026"}
    assert pc["enron"]["mean"] > 0.7 and pc["gulfstar_2026"]["mean"] < 0.3
    assert sum(pc["enron"]["histogram"]["counts"]) == result["n_per_corpus"]
    p = sc["pairs"]["enron|meridian_2001"]
    assert abs(p["auroc_first_above_second"]["value"] - 0.5) < 0.15
    assert sc["pairs"]["enron|gulfstar_2026"]["ks"]["value"] > p["ks"]["value"]
    # frozen: scoring is a pure function of the packets
    c = corpora()
    assert np.array_equal(scorer.score(c["enron"]), scorer.score(c["enron"]))


def test_frozen_scorer_round_trips(tmp_path, scorer):
    path = tmp_path / "s.pkl"
    sha = scorer.save(path)
    s2 = T.FrozenScorer.load(path)
    assert s2.meta["sha256"] == sha and s2.auditor == "structure_logreg"
    c = corpora()
    assert np.allclose(s2.score(c["meridian_2001"]), scorer.score(c["meridian_2001"]))


def test_bootstrap_energy_distance_is_not_inflated_by_resampling():
    rng = np.random.default_rng(0)
    sl = T.SideLengths({"a": rng.normal(0, 1, (200, 4)), "b": rng.normal(0, 1, (200, 4))})
    boot = T.Boot({"a": [f"r{i % 20}" for i in range(200)], "b": [f"s{i % 20}" for i in range(200)]}, 200, 0)
    e = boot.est(lambda b: sl.energy("a", "b", *((None, None) if b is None else (boot.idx["a"][b], boot.idx["b"][b]))))
    assert abs(e["value"]) < 0.05 and e["ci95"][0] < 0.02


def test_too_few_packets_is_reported_not_raised():
    c = {k: packs(5, 0, prefix=k, seed=i, words=MW) for i, k in enumerate(("enron", "a", "b"))}
    assert "error" in T.analyze(c, UNIT, n_boot=5)


def test_sealed_splits_are_refused():
    for s in ("final", "A-train:2001-10-01..2001-12-01"):
        with pytest.raises(PermissionError):
            T.parse_split(s)
    assert T.parse_split("G-dev") == ("G-dev", None)


def test_feature_groups_partition_the_features():
    for u in T.UNITS:
        assert sorted(f for g in T.FEATURE_GROUPS[u].values() for f in g) == sorted(T.FEATURES[u])


def test_ablation_replaces_only_the_group():
    assert T.ablate(["Crude cargo for the power desk in 2025"], "industry", LEX) == ["x x for the x desk in 2025"]
    assert T.ablate(["in 2025"], "era", LEX) == ["in 0"]


def _table(run: str, seed: int) -> S.Table:
    rng = random.Random(seed)
    people = [f"{run}p{i}" for i in range(6)]
    rows, t = [], 1e9
    for k in range(200):
        s = rng.choice(people)
        to = rng.sample([p for p in people if p != s], rng.randint(1, 3))
        t += rng.uniform(600, 7200)
        rows.append({"id": f"{run}:{k}", "sender": s, "to": to, "cc": [], "t": t, "hour": rng.randint(0, 23),
                     "weekday": rng.randint(0, 6), "thread": f"{run}:th{k // 3}", "status": "reply" if k % 3 else "new",
                     "n_words": 20, "custodian": True, "body": "x", "run": run})
    return S.Table(rows, set(people), {p: "org" for p in people})


def test_merged_run_summaries_match_the_pooled_summary():
    tabs = [_table("r1", 1), _table("r2", 2)]
    merged = S.scalars(T.merge_summaries([T.summary_parts(t) for t in tabs]))
    pooled = S.scalars(S.summarize(S.concat(tabs)))
    for k, v in pooled.items():
        if v is not None:
            assert merged[k] == pytest.approx(v, rel=1e-9, abs=1e-12), k


def test_table_packets_keep_is_seeded_and_bounded():
    t = _table("r1", 1)
    a, b = T.table_packets(t, "group", keep=5, seed=0, key="r1"), T.table_packets(t, "group", keep=5, seed=0, key="r1")
    assert len(a) == 5 and a.texts == b.texts and np.array_equal(a.Xs, b.Xs)


def test_corpus_sides_cover_every_pair():
    parts = [T.summary_parts(_table(f"r{i}", i)) for i in range(4)]
    c = T.corpus_sides(parts[0], {"m": parts[1:3], "g": parts[2:]}, n_boot=5, seed=0)
    k = next(k for k, v in c["metrics"].items() if any(v.values()))
    assert set(c["metrics"][k]) == {"enron|m", "enron|g", "m|g"}


def test_scenario_lexicon_labels_world_specific_tokens(tmp_path):
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text("setting:\n  start: '2001-08-06'\ntaxonomy:\n  power: the power desk\nagents:\n- id: kenneth_lay\n")
    b.write_text("setting:\n  start: '2025-01-06'\ntaxonomy:\n  crude: the crude desk\nagents:\n- id: ann_smith\n")
    lex = T.scenario_lexicon([a, b])
    assert lex["power"] == "industry" and lex["crude"] == "industry"
    assert lex["kenneth"] == "organizational_structure" and "desk" not in lex


def test_fixed_scale_makes_a_side_independent_of_the_other_corpora():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, (150, 3)), rng.normal(0.3, 1, (150, 3))
    near, far = rng.normal(0, 1, (150, 3)), rng.normal(0, 8, (150, 3))
    pooled = [T.SideLengths({"a": a, "b": b, "w": w}).energy("a", "b") for w in (near, far)]
    fixed = [T.SideLengths({"a": a, "b": b, "w": w}, ref="b").energy("a", "b") for w in (near, far)]
    assert abs(pooled[0] - pooled[1]) > 0.05
    assert abs(fixed[0] - fixed[1]) < 1e-12
