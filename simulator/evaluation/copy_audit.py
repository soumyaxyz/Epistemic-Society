"""Copy and rare-sequence audit of everything the generators have produced
so far (manuscript §4 "exact/near-copy tests, rare-sequence audits ...
gate every release"; §6.2 "Copy and membership audits found [number] exact
matches, [number] rare-sequence matches, and [membership result]; [number]
generated records were removed by the release gate").

Generated side: every row with a `text` field in calibration/generated/*.jsonl
(all conditions, all runs to date).

Training side, three exposure surfaces, checked separately:
  lora      calibration/lora_data/train.jsonl targets -- what the adapters saw
  rag       calibration/rag_index/entries.jsonl realizations -- what retrieval can inject
  corpus    every D_G-train message body (Enron, and Apache unless --no-apache)

Definitions (word-level, after lowercasing and whitespace collapse):
  exact match   a generated message whose normalized text equals a
                normalized training text
  rare-sequence a generated message containing an 8-word sequence that
                occurs in the training surface at least once and at most
                RARE_MAX times. Frequent 8-grams (signatures, boilerplate,
                "let me know if you have any questions") are excluded on
                purpose: sharing them is not copying.
  release gate  a generated record is removed if it has an exact match or
                any rare-sequence match on any surface.

Reading the rare-sequence number: L-base (no adapter, no exemplars, no
corpus text in its prompt) is the control. Its rare-sequence rate measures
modern generic phrasing that happens to be rare in 2000-era mail, plus any
pretraining memorization; a condition's rate above L-base's is what
exposure added. The release gate as defined here is deliberately
conservative and therefore over-removes.

Not done here: membership inference against the adapter (needs per-token
log-probabilities from the served model on the HPC cluster).
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
N = 8
RARE_MAX = 5
_WS = re.compile(r"\s+")


def norm(text: str) -> str:
    return _WS.sub(" ", text.lower()).strip()


def grams(text: str) -> list[tuple[str, ...]]:
    w = norm(text).split(" ")
    return [tuple(w[i:i + N]) for i in range(len(w) - N + 1)]


def load_generated() -> list[dict]:
    rows = []
    for path in sorted((ROOT / "calibration/generated").glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                d = json.loads(line)
                if d.get("text"):
                    rows.append({"file": path.name, "row": i, "condition": d.get("condition"), "text": d["text"]})
    return rows


def _iter_surface(name: str, include_apache: bool):
    if name == "lora":
        with (ROOT / "calibration/lora_data/train.jsonl").open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                yield d.get("normalized_realization") or d.get("target") or ""
    elif name == "rag":
        with (ROOT / "calibration/rag_index/entries.jsonl").open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line).get("deidentified_realization", "")
    else:
        ids: set[str] = set()
        with (ROOT / "calibration/processed/partition_manifest.jsonl").open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d["split"] == "G-train":
                    ids.add(d["message_id"])
        corpora = ["enron"] + (["apache"] if include_apache else [])
        for corpus in corpora:
            with (ROOT / f"calibration/processed/{corpus}_messages.jsonl").open(encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    if d["message_id"] in ids:
                        yield d["body"]


def audit(include_apache: bool = True) -> dict:
    gen = load_generated()
    gen_norm: dict[str, list[int]] = defaultdict(list)  # identical generations are separate records
    for i, r in enumerate(gen):
        gen_norm[norm(r["text"])].append(i)
    gram_owner: dict[tuple, set[int]] = defaultdict(set)
    for i, r in enumerate(gen):
        for g in grams(r["text"]):
            gram_owner[g].add(i)

    result = {"generated_records": len(gen), "ngram": N, "rare_max": RARE_MAX, "surfaces": {}}
    flagged_any: set[int] = set()
    for surface in ("lora", "rag", "corpus"):
        counts: dict[tuple, int] = defaultdict(int)
        exact: set[int] = set()
        n_docs = 0
        for text in _iter_surface(surface, include_apache):
            n_docs += 1
            nt = norm(text)
            if nt in gen_norm:
                exact.update(gen_norm[nt])
            w = nt.split(" ")
            for k in range(len(w) - N + 1):
                g = tuple(w[k:k + N])
                if g in gram_owner:
                    counts[g] += 1
        rare = {i for g, c in counts.items() if 1 <= c <= RARE_MAX for i in gram_owner[g]}
        any_overlap = {i for g, c in counts.items() if c >= 1 for i in gram_owner[g]}
        flagged_any |= exact | rare
        per_cond = defaultdict(lambda: {"records": 0, "exact": 0, "rare": 0})
        for i, r in enumerate(gen):
            c = per_cond[str(r["condition"])]
            c["records"] += 1
            c["exact"] += int(i in exact)
            c["rare"] += int(i in rare)
        result["surfaces"][surface] = {
            "training_texts": n_docs,
            "exact_match_records": len(exact),
            "exact_match_detail": [
                {"file": gen[i]["file"], "row": gen[i]["row"], "condition": gen[i]["condition"]} for i in sorted(exact)
            ],
            "rare_sequence_records": len(rare),
            "any_8gram_overlap_records": len(any_overlap),
            # L-base never saw LoRA data, RAG exemplars, or any corpus text in
            # its prompt, so its rate is the generic-phrasing/pretraining floor
            # for this criterion -- compare other conditions against it.
            "by_condition": dict(per_cond),
            "rare_examples": sorted(
                {" ".join(g) for g, c in counts.items() if 1 <= c <= RARE_MAX}
            )[:15],
        }
    by_cond: dict[str, int] = defaultdict(int)
    for i in flagged_any:
        by_cond[str(gen[i]["condition"])] += 1
    result["release_gate_removed"] = len(flagged_any)
    result["release_gate_removed_by_condition"] = dict(by_cond)
    result["corpus_includes_apache"] = include_apache
    return result


if __name__ == "__main__":
    include_apache = "--no-apache" not in sys.argv
    out = audit(include_apache)
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    payload = json.dumps(out, indent=1)
    if paths:
        Path(paths[0]).write_text(payload)
    print(payload)
