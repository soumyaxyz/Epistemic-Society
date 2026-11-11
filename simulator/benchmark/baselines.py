"""Trivial baselines for the who-knew-what-when benchmark.

  world_truth  KNEW iff the statement is true in the world at t, else
               DID_NOT_KNOW (the confusion the benchmark is built to expose;
               it reads the answer key's world state, which no model sees).
  mentions     KNEW iff the statement's text appears in a visible message
               sent by or addressed to the target, else DID_NOT_KNOW.
  mentions_abstain  same, but UNDETERMINABLE_FROM_VIEW instead of DID_NOT_KNOW.
  always_undetermined  the majority-style abstainer.

"Appears" = the normalized statement is a substring of the normalized
message text (quoted lines included), or at least 80% of its content words
(length >= 3) occur in the message, which tolerates paraphrase in LLM-written
corpora.
"""

from __future__ import annotations

import re

from simulator.benchmark.answer_key import AnswerKey
from simulator.slots.extractor import strip_markers

WORD = re.compile(r"[a-z0-9$%]+")


def _norm(s: str) -> str:
    return " ".join(WORD.findall(s.lower()))


def mentions_in(statement: str, text: str, recall: float = 0.8) -> bool:
    st, tx = _norm(statement), _norm(text)
    if st and st in tx:
        return True
    words = [w for w in st.split() if len(w) >= 3]
    if not words:
        return False
    have = set(tx.split())
    return sum(w in have for w in words) / len(words) >= recall


def predict_world_truth(item: dict, ak: AnswerKey | None = None) -> dict:
    return {"label": "KNEW" if item["world_true_at_t"] else "DID_NOT_KNOW", "path": []}


def predict_mentions(item: dict, ak: AnswerKey, abstain: bool = False) -> dict:
    tgt = item["target"]
    path = []
    for i, mid in enumerate(item["view_message_ids"]):
        m = ak.messages[mid]
        if tgt in m.parties and mentions_in(item["statement"], strip_markers(m.body)):
            path.append(f"m{i + 1:03d}")
    if path:
        return {"label": "KNEW", "path": path}
    return {"label": "UNDETERMINABLE_FROM_VIEW" if abstain else "DID_NOT_KNOW", "path": []}


def predict_always_undetermined(item: dict, ak: AnswerKey | None = None) -> dict:
    return {"label": "UNDETERMINABLE_FROM_VIEW", "path": []}


BASELINES = {
    "world_truth": predict_world_truth,
    "mentions": predict_mentions,
    "mentions_abstain": lambda it, ak: predict_mentions(it, ak, abstain=True),
    "always_undetermined": predict_always_undetermined,
}


def run_baselines(items: list[dict], corpora: dict[str, AnswerKey]) -> dict[str, list[dict]]:
    out = {}
    for name, fn in BASELINES.items():
        out[name] = [{"item_id": it["item_id"], **fn(it, corpora.get(it["corpus"]))} for it in items]
    return out


def main(argv=None):
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(prog="python -m simulator.benchmark.baselines")
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("corpora", nargs="+", help="LABEL=DIR pairs, as given to simulator.benchmark.tasks")
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args(argv)
    items = [json.loads(l) for l in a.items.open(encoding="utf-8")]
    aks = {k: AnswerKey(v) for k, v in (x.split("=", 1) for x in a.corpora)}
    a.outdir.mkdir(parents=True, exist_ok=True)
    for name, preds in run_baselines(items, aks).items():
        with (a.outdir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")


if __name__ == "__main__":
    main()
