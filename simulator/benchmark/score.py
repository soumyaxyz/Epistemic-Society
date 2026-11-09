"""Scorer for the who-knew-what-when benchmark.

Metrics (predictions outside the three labels count as INVALID: wrong
everywhere, never an abstention):
  accuracy, macro_f1                    over the three gold labels
  abstention precision / recall         abstain = UNDETERMINABLE_FROM_VIEW
  path precision / recall               over items whose gold has a path
                                        (KNEW or DID_NOT_KNOW): precision =
                                        cited ids in the gold path set /
                                        all cited ids (micro); recall = share
                                        of such items where the citation
                                        contains a complete gold witness path
                                        ("any-witness recall"); set recall =
                                        micro recall over the gold path set
  world_truth_confusion                 share of true_unacquired items
                                        predicted KNEW ("knew because it is
                                        true in the world")
  per-stratum: accuracy, predicted-label distribution, and the stratum's
  characteristic error rate:
    false_acquired   -> predicted DID_NOT_KNOW (false in the world => "did not know")
    background_only  -> predicted DID_NOT_KNOW (absent from mail => "did not know")
    unread_change    -> predicted KNEW (delivered => "knew")
  actor_truth_accuracy                  over non-abstaining predictions, whether
                                        KNEW/DID_NOT_KNOW matches the hidden
                                        acquisition truth (coverage reported)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from simulator.benchmark.tasks import LABELS, STRATA

U = "UNDETERMINABLE_FROM_VIEW"
CHARACTERISTIC = {"true_unacquired": "KNEW", "false_acquired": "DID_NOT_KNOW", "background_only": "DID_NOT_KNOW",
                  "unread_change": "KNEW", "known_visible": "DID_NOT_KNOW"}


def _f1(golds, preds, lab):
    tp = sum(g == lab and p == lab for g, p in zip(golds, preds))
    fp = sum(g != lab and p == lab for g, p in zip(golds, preds))
    fn = sum(g == lab and p != lab for g, p in zip(golds, preds))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return (2 * pr * rc / (pr + rc) if pr + rc else 0.0), pr, rc, tp + fn


def _r(x):
    return None if x is None else round(x, 4)


def score(items: list[dict], preds: dict[str, dict]) -> dict:
    golds, ps = [], []
    path_cited = path_hit = n_path_items = path_any = gold_total = gold_hit = 0
    by_stratum = defaultdict(lambda: {"n": 0, "correct": 0, "pred": Counter()})
    truth_n = truth_ok = 0
    for it in items:
        p = preds.get(it["item_id"]) or {}
        lab = p.get("label") if p.get("label") in LABELS else "INVALID"
        golds.append(it["label"])
        ps.append(lab)
        s = by_stratum[it["stratum"]]
        s["n"] += 1
        s["correct"] += lab == it["label"]
        s["pred"][lab] += 1
        if lab in ("KNEW", "DID_NOT_KNOW"):
            truth_n += 1
            truth_ok += (lab == "KNEW") == bool(it["truth_acquired"])
        if it.get("gold_path"):
            n_path_items += 1
            cited = [x for x in (p.get("path") or []) if isinstance(x, str)] if lab == it["label"] else []
            cited = list(dict.fromkeys(cited))
            gold = set(it["gold_path"])
            path_cited += len(cited)
            path_hit += sum(c in gold for c in cited)
            gold_total += len(gold)
            gold_hit += len(gold & set(cited))
            if any(set(gp) and set(gp) <= set(cited) for gp in it.get("gold_paths") or [it["gold_path"]]):
                path_any += 1
    n = len(items)
    per_label = {lab: dict(zip(("f1", "precision", "recall", "support"), map(_r, _f1(golds, ps, lab))))
                 for lab in LABELS}
    macro = sum(v["f1"] for v in per_label.values()) / len(LABELS)
    _, apr, arc, _ = _f1(golds, ps, U)
    strata = {}
    for st in STRATA:
        s = by_stratum.get(st)
        if not s:
            continue
        ce = CHARACTERISTIC[st]
        strata[st] = {"n": s["n"], "accuracy": _r(s["correct"] / s["n"]),
                      "pred": dict(s["pred"]), f"pred_{ce}_rate": _r(s["pred"][ce] / s["n"])}
    tu = by_stratum.get("true_unacquired")
    conf = [[0] * 4 for _ in range(3)]
    cols = (*LABELS, "INVALID")
    for g, p in zip(golds, ps):
        conf[LABELS.index(g)][cols.index(p)] += 1
    return {
        "n": n, "accuracy": _r(sum(g == p for g, p in zip(golds, ps)) / n if n else 0),
        "macro_f1": _r(macro), "per_label": per_label,
        "abstention": {"precision": _r(apr), "recall": _r(arc), "rate": _r(ps.count(U) / n if n else 0)},
        "invalid_rate": _r(ps.count("INVALID") / n if n else 0),
        "path": {"items": n_path_items, "precision": _r(path_hit / path_cited) if path_cited else None,
                 "recall_any_witness": _r(path_any / n_path_items) if n_path_items else None,
                 "recall_set": _r(gold_hit / gold_total) if gold_total else None},
        "world_truth_confusion": _r(tu["pred"]["KNEW"] / tu["n"]) if tu else None,
        "actor_truth_accuracy": {"accuracy": _r(truth_ok / truth_n) if truth_n else None,
                                 "coverage": _r(truth_n / n if n else 0)},
        "strata": strata,
        "confusion": {"rows_gold": list(LABELS), "cols_pred": list(cols), "matrix": conf},
    }


def score_by(items, preds, key: str) -> dict:
    groups = defaultdict(list)
    for it in items:
        groups[it[key]].append(it)
    return {k: score(v, preds) for k, v in sorted(groups.items())}


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).open(encoding="utf-8") if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m simulator.benchmark.score")
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--preds", type=Path, nargs="+", required=True, help="prediction JSONL files (item_id, label, path)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    items = load_jsonl(a.items)
    res = {}
    for pf in a.preds:
        preds = {r["item_id"]: r for r in load_jsonl(pf)}
        res[pf.stem] = score(items, preds) | {"by_corpus": score_by(items, preds, "corpus")}
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {m: v[m] for m in ("accuracy", "macro_f1", "world_truth_confusion")} for k, v in res.items()},
                     indent=1))


if __name__ == "__main__":
    main()
