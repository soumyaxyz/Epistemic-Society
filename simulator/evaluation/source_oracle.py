"""E3/E4 adversarial source oracle (PLAN.md Phase 6, manuscript section
5.2/Table 4): "given a held-out mailbox or communication-group record, can
an adversary identify whether it came from the real corpus or Epistemic
Society?"

Scope reduction, documented (2026-09-06, one-day budget): message-level
only (the manuscript's PRIMARY unit is mailbox/group windows -- not reached
today, flagged rather than faked). "From-scratch metadata... auditor" per
5.2 -- classifier two-sample test on stylometric/structural features, not
raw text, matching the manuscript's own stated primary contamination-
resistant auditor family. MMD reported as the secondary diagnostic named
in the same section. Real messages are drawn from D_A-train (Enron), the
partition specifically reserved for oracle training/calibration and never
touched while fitting the generator, per docs/dataset_audit.md.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score

_QUESTION = re.compile(r"\?")
_GREETING = re.compile(r"^\s*(hi|hello|dear|hey|good morning|good afternoon)\b", re.IGNORECASE)
_SIGNOFF = re.compile(r"\b(regards|thanks|thank you|best|sincerely|cheers)\b", re.IGNORECASE)

FEATURE_NAMES = ["log_word_count", "questions_per_100words", "has_greeting", "has_signoff", "avg_sentence_len"]


def features_from_text(text: str) -> list[float]:
    words = text.split()
    n = max(len(words), 1)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    avg_sent_len = n / max(len(sentences), 1)
    first_lines = "\n".join(text.splitlines()[:2])
    return [
        float(np.log1p(n)),
        100.0 * len(_QUESTION.findall(text)) / n,
        1.0 if _GREETING.search(first_lines) else 0.0,
        1.0 if _SIGNOFF.search(text[-200:]) else 0.0,
        avg_sent_len,
    ]


def load_real_reference(
    messages_path: Path, manifest_path: Path, corpus: str, split: str, n: int, seed: int = 0
) -> list[str]:
    ids = set()
    with manifest_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["source_corpus"] == corpus and d["split"] == split:
                ids.add(d["message_id"])
    rng = np.random.RandomState(seed)
    texts = []
    with messages_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["message_id"] in ids and len(d["body"].split()) >= 5:
                texts.append(d["body"])
    rng.shuffle(texts)
    return texts[:n]


def load_synthetic(generated_path: Path, condition: str) -> list[str]:
    texts = []
    with generated_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["condition"] == condition and d["text"]:
                texts.append(d["text"])
    return texts


def rbf_mmd2(x: np.ndarray, y: np.ndarray, gamma: float | None = None) -> float:
    """Unbiased RBF-kernel MMD^2 -- the manuscript's named secondary
    diagnostic alongside the classifier two-sample test."""
    if gamma is None:
        z = np.vstack([x, y])
        d2 = np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=-1)
        gamma = 1.0 / (np.median(d2[d2 > 0]) + 1e-9)

    def kernel(a, b):
        d2 = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)
        return np.exp(-gamma * d2)

    kxx, kyy, kxy = kernel(x, x), kernel(y, y), kernel(x, y)
    m, n = len(x), len(y)
    kxx_sum = (kxx.sum() - np.trace(kxx)) / (m * (m - 1))
    kyy_sum = (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
    kxy_sum = kxy.sum() / (m * n)
    return float(kxx_sum + kyy_sum - 2 * kxy_sum)


@dataclass
class OracleResult:
    condition: str
    n_real: int
    n_synthetic: int
    auroc: float
    delta: float  # 2*(AUROC-0.5)
    mmd2: float


def run_oracle(real_texts: list[str], synthetic_texts: list[str], condition: str) -> OracleResult:
    X_real = np.array([features_from_text(t) for t in real_texts])
    X_synth = np.array([features_from_text(t) for t in synthetic_texts])
    X = np.vstack([X_real, X_synth])
    y = np.array([0] * len(X_real) + [1] * len(X_synth))  # 1 = synthetic

    mu, sigma = X.mean(axis=0), X.std(axis=0) + 1e-9
    Xz = (X - mu) / sigma

    n_splits = min(5, min(np.bincount(y)))
    if n_splits < 2:
        auroc = float("nan")
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        proba = cross_val_predict(LogisticRegression(max_iter=1000), Xz, y, cv=cv, method="predict_proba")[:, 1]
        auroc = roc_auc_score(y, proba)

    mmd2 = rbf_mmd2(Xz[y == 0], Xz[y == 1])
    return OracleResult(
        condition=condition,
        n_real=len(real_texts),
        n_synthetic=len(synthetic_texts),
        auroc=auroc,
        delta=2 * (auroc - 0.5),
        mmd2=mmd2,
    )


if __name__ == "__main__":
    real = load_real_reference(
        Path("calibration/processed/enron_messages.jsonl"),
        Path("calibration/processed/partition_manifest.jsonl"),
        "enron",
        "A-train",
        n=200,
    )
    gen_path = Path("calibration/generated/controlled_realization.jsonl")
    results = []
    for condition in ["L-base", "L-arch", "L-rag", "L-lora", "L-combined"]:
        synth = load_synthetic(gen_path, condition)
        if not synth:
            continue
        results.append(run_oracle(real, synth, condition))

    for r in results:
        print(json.dumps(r.__dict__, indent=2))

    Path("calibration/generated/oracle_results.json").write_text(
        json.dumps([r.__dict__ for r in results], indent=2)
    )
