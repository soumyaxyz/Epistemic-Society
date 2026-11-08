"""Membership inference against the LoRA adapter (manuscript §4 "membership-
style tests ... gate every release"; §6.2 "[membership result]").

Members: Enron rows of calibration/lora_data/train.jsonl (what the adapter
was fine-tuned on). Non-members: Enron D_G-train messages that the
reservoir sampler in build_lora_data.py did NOT pick, turned into pairs with
the same code path (deidentify, speech act, urgency, status, archetype from
enron_roles.json). Same split, same period, same construction, so the two
sets are exchangeable except for training membership -- the standard
requirement for a valid membership audit.

Score (a reference-calibrated likelihood ratio, as in LiRA/RMIA with the
base model as the single reference): per-token log-likelihood of the
realization under the adapter minus under the base model, each computed in
the exact chat format used for training (train_lora.format_example). Both
models are served by the same vLLM LoRA server: model "archetype" (adapter)
and "pkg-sim" (base).

Reported: AUC, TPR at 1% and 0.1% FPR (the latter unstable at n=500), and
the mean score gap. AUC 0.5 = no membership signal.
"""

from __future__ import annotations

import json
import os
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from calibration.deidentify import deidentify, infer_speech_act, infer_status, infer_urgency  # noqa: E402

URL = os.environ.get("LORA_URL", "http://127.0.0.1:18001/v1/completions")


def to_instruction(ex: dict) -> str:  # copied verbatim from ops/hpc/train_lora.py
    return (
        f"Write an email realization for archetype '{ex['archetype']}', "
        f"channel {ex['channel']}, act {ex['act']}, urgency {ex['urgency']}, "
        f"status {ex.get('status', 'unspecified')}. "
        f"Use these fact-slot types where relevant: {', '.join(ex['allowed_fact_slots']) or 'none'}."
    )


def chat_text(ex: dict, with_answer: bool) -> str:
    # Qwen2.5 chat template (what tokenizer.apply_chat_template produces, incl. default system prompt)
    s = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
         f"<|im_start|>user\n{to_instruction(ex)}<|im_end|>\n<|im_start|>assistant\n")
    return s + (ex["normalized_realization"] + "<|im_end|>\n" if with_answer else "")


def logprob(model: str, text: str) -> tuple[float, int]:
    body = json.dumps({"model": model, "prompt": text, "max_tokens": 1, "temperature": 0,
                       "prompt_logprobs": 0}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read())
    lps = out["choices"][0]["prompt_logprobs"]
    total = 0.0
    for entry in lps[1:]:
        # with prompt_logprobs=0 vLLM returns the actual prompt token (plus top-0 = none)
        total += max(v["logprob"] for v in entry.values()) if len(entry) == 1 else \
            next(v["logprob"] for v in entry.values() if v.get("rank") is not None and v["rank"] >= 1)
    return total, len(lps)


def answer_score(model: str, ex: dict) -> tuple[float, int]:
    full, n_full = logprob(model, chat_text(ex, True))
    pre, n_pre = logprob(model, chat_text(ex, False))
    return full - pre, n_full - n_pre


def build_sets(n: int, seed: int = 0) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    train = [json.loads(l) for l in open(ROOT / "calibration/lora_data/train.jsonl", encoding="utf-8")]
    members = [t for t in train if t["archetype"].startswith("enron")]
    member_texts = {t["normalized_realization"] for t in members}
    ids = set()
    with open(ROOT / "calibration/processed/partition_manifest.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["source_corpus"] == "enron" and d["split"] == "G-train":
                ids.add(d["message_id"])
    roles = json.loads((ROOT / "calibration/processed/enron_roles.json").read_text())
    cands = []
    with open(ROOT / "calibration/processed/enron_messages.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["message_id"] not in ids or d["sender"] not in roles:
                continue
            body = d["body"] or ""
            if len(body.split()) < 5:
                continue
            real, slots = deidentify(body)
            real = real[:2000]
            if real in member_texts:
                continue
            cands.append({"archetype": roles[d["sender"]]["archetype_id"], "channel": "email",
                          "relationship": "unspecified", "act": infer_speech_act(body),
                          "urgency": infer_urgency(body), "status": infer_status(d["subject"]),
                          "allowed_fact_slots": slots, "normalized_realization": real})
    # match the members' archetype mix
    by_arch: dict[str, list[dict]] = {}
    for c in cands:
        by_arch.setdefault(c["archetype"], []).append(c)
    mem = rng.sample(members, min(n, len(members)))
    non = []
    for m_ in mem:
        pool = by_arch.get(m_["archetype"]) or cands
        non.append(pool.pop(rng.randrange(len(pool))))
    return mem, non


def tpr_at(fpr, tpr, target):
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0


def main(n: int = 500, out_path: str = "results/membership_audit.json") -> dict:
    mem, non = build_sets(n)
    items = [(ex, 1) for ex in mem] + [(ex, 0) for ex in non]

    def score(item):
        ex, y = item
        la, na = answer_score("archetype", ex)
        lb, nb = answer_score("pkg-sim", ex)
        return (la - lb) / max(na, 1), y

    with ThreadPoolExecutor(max_workers=32) as pool:
        res = list(pool.map(score, items))
    s = np.array([r[0] for r in res])
    y = np.array([r[1] for r in res])
    auc = roc_auc_score(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    out = {
        "members": int(y.sum()), "non_members": int((1 - y).sum()),
        "score": "per-token logp(adapter) - logp(base), training chat format",
        "auc": float(auc), "tpr_at_1pct_fpr": tpr_at(fpr, tpr, 0.01), "tpr_at_0.1pct_fpr": tpr_at(fpr, tpr, 0.001),
        "mean_score_members": float(s[y == 1].mean()), "mean_score_non_members": float(s[y == 0].mean()),
        "adapter": "qwen14b_archetype (r=16, 1 epoch)", "base": "Qwen2.5-14B-Instruct",
    }
    Path(out_path).write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    print(json.dumps(main(int(sys.argv[1]) if len(sys.argv) > 1 else 500), indent=1))
