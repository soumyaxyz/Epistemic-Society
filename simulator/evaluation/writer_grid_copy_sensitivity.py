"""Writer-grid scores with retrieval-copied outputs removed.

An output is flagged when its normalized text equals a retrieval exemplar or
it shares an 8-gram with the retrieval index that occurs there at most
RARE_MAX times (copy_audit definitions). Every arm is rescored on its
unflagged rows, so the comparison stays like-for-like.

    python -m simulator.evaluation.writer_grid_copy_sensitivity
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from simulator.evaluation.copy_audit import RARE_MAX, ROOT, grams, norm
from simulator.evaluation.score_writer_grid import SKELETONS, strip_quoted, style_auc, text_auc
from simulator.runlog import Run

GRID = ROOT / "results/writer_grid"
RAG = ROOT / "calibration/rag_index/entries.jsonl"
OUT = ROOT / "results/writer_grid_copy_sensitivity.json"


def main() -> None:
    rag_texts = [json.loads(l)["deidentified_realization"] for l in RAG.open(encoding="utf-8")]
    rag_exact = {norm(t) for t in rag_texts}
    gram_count: Counter = Counter()
    for t in rag_texts:
        gram_count.update(set(grams(t)))
    refs = {}
    for l in SKELETONS.open(encoding="utf-8"):
        s = json.loads(l)
        refs[s["skeleton_id"]] = strip_quoted(s["reference"])
    groups: dict[str, list[dict]] = defaultdict(list)
    inputs = [p for p in sorted(GRID.glob("*.jsonl")) if not p.name.endswith(".prerepair.jsonl")]
    for f in inputs:
        for l in f.open(encoding="utf-8"):
            r = json.loads(l)
            groups[f"{r['model']}|{r['arm']}"].append(r)
    out = {}
    for key, rows in sorted(groups.items()):
        ok = [r for r in rows if r["text"].strip() and refs[r["skeleton_id"]]]
        flag = [norm(r["text"]) in rag_exact or any(1 <= gram_count.get(g, 0) <= RARE_MAX for g in grams(r["text"]))
                for r in ok]
        keep = [r for r, f in zip(ok, flag) if not f]
        rec = {"n": len(ok), "flagged": sum(flag), "flag_rate": round(sum(flag) / max(len(ok), 1), 4)}
        if len(keep) >= 100:
            real = [refs[r["skeleton_id"]] for r in keep]
            synth = [strip_quoted(r["text"]) for r in keep]
            rec["text_delta_clean"] = round(2 * (text_auc(real, synth) - .5), 4)
            rec["style_delta_clean"] = round(2 * (style_auc(real, synth)[0] - .5), 4)
        out[key] = rec
        print(key, rec, flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    run = Run("writer_grid_copy_sensitivity", {"rare_max": RARE_MAX, "surface": "rag_index", "ngram": 8},
              inputs=[RAG, SKELETONS, *inputs], manifest_path=OUT.with_suffix(".manifest.json"))
    run.outputs, run.metrics = [OUT], {"n_groups": len(out)}
    run.write()


if __name__ == "__main__":
    main()
