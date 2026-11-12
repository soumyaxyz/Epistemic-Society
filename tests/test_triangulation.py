"""Triangulation of C_M, C_G and held-out Enron (simulator/evaluation/triangulation.py) on synthetic packets."""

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


def packs(n, shift, *, prefix, seed, words):
    rng = np.random.default_rng(seed)
    r = random.Random(seed)
    Xs = rng.normal(0, 1, (n, NF)) + shift
    texts = [" ".join(r.choice(words) for _ in range(25)) for _ in range(n)]
    p = T.Packs(Xs, np.zeros((n, 5)), texts, [f"{prefix}{i % 12}" for i in range(n)])
    return p.with_texts(texts)


def shift(**kw):
    v = np.zeros(NF)
    for k, x in kw.items():
        v[F[k]] = x
    return v


MW = ("power", "gas", "the", "we", "deal")
GW = ("crude", "cargo", "the", "we", "deal")


@pytest.fixture(scope="module")
def result():
    # C_M and C_G differ on organizational structure (and industry words); Enron sits on C_M's side,
    # with a small offset of its own on a generic feature.
    org = shift(external_share=2.0, log_distinct_rec=2.0)
    train = {"M": packs(150, 0, prefix="m", seed=1, words=MW), "G": packs(150, org, prefix="g", seed=2, words=GW)}
    test = {"M": packs(150, 0, prefix="mt", seed=3, words=MW), "G": packs(150, org, prefix="gt", seed=4, words=GW),
            "E": packs(150, shift(burstiness=0.3), prefix="e", seed=5, words=MW)}
    return T.triangulate(train, test, UNIT, lexicon=LEX, n_boot=50, perm_repeats=2)


def test_keys(result):
    for k in ("f_MG", "placement", "sides", "attribution"):
        assert k in result
    assert set(result["f_MG"]) == set(T.AUDITORS)


def test_f_MG_separates_the_worlds_on_held_out_runs(result):
    m = result["f_MG"]["structure_logreg"]["held_out_M_vs_G"]
    assert m["auroc"] > 0.9 and m["auroc_ci95"][0] <= m["auroc"] <= m["auroc_ci95"][1]
    assert result["f_MG"]["text"]["held_out_M_vs_G"]["auroc"] > 0.9


def test_enron_lands_on_meridians_side(result):
    p = result["placement"]["structure_logreg"]
    assert p["mean_P_M_given_C_E"]["value"] > 0.8
    assert p["placement_index"]["value"] > 0.8
    assert abs(p["auroc_C_E_vs_C_M"]["value"] - 0.5) < 0.15
    assert sum(p["P_M_given"]["C_E"]["histogram"]["counts"]) == result["n_test_per_corpus"]
    assert 0 <= p["two_sample_C_E_vs_C_M"]["ks_pvalue"] <= 1


def test_side_lengths(result):
    for ch in T.CHANNELS:
        assert set(result["sides"][ch]) >= {"energy", "ks_mean", "js_mean"}
    e = result["sides"]["structure"]["energy"]
    assert e["d_EM"]["value"] < e["d_EG"]["value"]
    assert e["d_EG_minus_d_EM"]["value"] > 0
    assert abs(e["d_EG_minus_d_MG"]["value"]) < 0.5 * e["d_MG"]["value"]


def test_attribution_ranks_the_scenario_group_first_on_both_comparisons(result):
    a = result["attribution"]["primary"]["structure_logreg"]
    assert "industry" not in a["groups"]  # no structure feature belongs to industry
    assert a["rank_held_out_C_M_vs_C_G"][0] == "organizational_structure"
    assert a["rank_C_E_as_M_vs_C_G"][0] == "organizational_structure"
    assert a["rank_correlation"]["value"] > 0
    t = result["attribution"]["primary"]["text"]
    assert t["rank_held_out_C_M_vs_C_G"][0] == "industry"
    x = result["attribution"]["extra_distance_contribution"]
    assert x["structure_rank"][0] == "organizational_structure" and x["text_rank"][0] == "industry"


def test_bootstrap_energy_distance_is_not_inflated_by_resampling():
    rng = np.random.default_rng(0)
    M = {"a": rng.normal(0, 1, (200, 4)), "b": rng.normal(0, 1, (200, 4))}
    sl = T.SideLengths(M)
    boot = T.Boot({"a": [f"r{i % 20}" for i in range(200)], "b": [f"s{i % 20}" for i in range(200)]}, 200, 0)
    e = boot.est(lambda b: sl.energy("a", "b", *((None, None) if b is None else (boot.idx["a"][b], boot.idx["b"][b]))))
    assert abs(e["value"]) < 0.05 and e["ci95"][0] < 0.02  # same distribution: the interval reaches zero


def test_too_few_packets_is_reported_not_raised():
    p = {r: packs(5, 0, prefix=r, seed=i, words=MW) for i, r in enumerate("MGE")}
    assert "error" in T.triangulate(p, p, UNIT, n_boot=5)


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


def test_corpus_sides_have_intervals():
    parts = [T.summary_parts(_table(f"r{i}", i)) for i in range(4)]
    c = T.corpus_sides(parts[0], parts[1:3], parts[2:], n_boot=5, seed=0)
    k = next(k for k, v in c["metrics"].items() if v)
    assert set(c["metrics"][k]) == {"d_EM", "d_EG", "d_MG", "d_EG_minus_d_EM", "d_EG_minus_d_MG"}


def test_scenario_lexicon_labels_world_specific_tokens(tmp_path):
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text("setting:\n  start: '2001-08-06'\ntaxonomy:\n  power: the power desk\nagents:\n- id: kenneth_lay\n")
    b.write_text("setting:\n  start: '2025-01-06'\ntaxonomy:\n  crude: the crude desk\nagents:\n- id: ann_smith\n")
    lex = T.scenario_lexicon([a, b])
    assert lex["power"] == "industry" and lex["crude"] == "industry"
    assert lex["kenneth"] == "organizational_structure" and "desk" not in lex
