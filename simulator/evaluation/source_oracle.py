"""E3/E4 adversarial source oracle (PLAN.md Phase 6, manuscript section
5.2/Table 4): "given a held-out mailbox or communication-group record, can
an adversary identify whether it came from the real corpus or Epistemic
Society?"

"From-scratch metadata... auditor" per 5.2 -- classifier two-sample test on
stylometric/structural features, not raw text, matching the manuscript's
own stated primary contamination-resistant auditor family. MMD reported as
the secondary diagnostic named in the same section. Real messages are
drawn from D_A-train (Enron), the partition specifically reserved for
oracle training/calibration and never touched while fitting the generator,
per docs/dataset_audit.md.

Scale, updated 2026-09-07: `run_oracle` (message-level, 2026-09-06) and
`run_packet_oracle` (mailbox/group-window, 2026-09-07, calibration/
packetize.py) share the same feature-then-classify-then-MMD pipeline via
`_evaluate` -- only the feature vector differs (`features_from_text` for a
single message's raw text, `packet_features` for a Packet's joint text
plus timing/topology). See calibration/packetize.py's own docstring for
exactly how mailbox/group packets are built and where the synthetic side
is still honestly limited (no live extended-timeline generation run
exists to draw a real synthetic group-window packet from).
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

from calibration.packetize import Packet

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


PACKET_FEATURE_NAMES = FEATURE_NAMES + [
    "log_n_messages",
    "n_distinct_recipients",
    "log_span_hours",
    "log_mean_gap_hours",
]


def packet_features(packet: Packet) -> list[float]:
    """Joint-text stylometric features (features_from_text over every
    message in the packet concatenated) plus packet-level timing/topology.
    span_hours/mean_gap_hours are 0.0 for every synthetic mailbox packet
    (calibration/packetize.py's Packet.timestamps are all None there) --
    not a smoothed-over gap, a real structural tell a classifier can use,
    exactly the kind of thing this auditor family exists to catch."""
    return features_from_text(packet.joint_text) + [
        float(np.log1p(packet.n_messages)),
        float(packet.n_distinct_recipients),
        float(np.log1p(packet.span_hours)),
        float(np.log1p(packet.mean_gap_hours)),
    ]


def greeting_rate(texts: list[str]) -> tuple[float, int]:
    """Diagnostic requested by Laptop-ES (2026-09-07): is a named
    salutation itself the tell behind the mailbox re-score's text-only
    regression, separate from prose style? Direct answer, not an ablation:
    `features_from_text`'s `has_greeting`/`has_signoff` flags are pure
    presence checks -- they carry no word-identity information at all
    (confirmed: a first attempt at a "strip the names" ablation that
    DELETED the greeting/signoff line entirely just zeroed those two
    features outright for both sides, which measures "what if this
    feature didn't exist," not "does the specific name matter" -- a
    confound, not a real test, caught before being reported). The real,
    clean question is simpler: how often does each side actually greet by
    name at all? Returns (rate, n) over every message in the given texts.
    """
    hits = sum(1 for t in texts if _GREETING.search("\n".join(t.splitlines()[:2])))
    return (hits / len(texts) if texts else 0.0), len(texts)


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
    unit: str = "message"  # "message" | "mailbox" | "group"


def _evaluate(X_real: np.ndarray, X_synth: np.ndarray, condition: str, unit: str) -> OracleResult:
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
        n_real=len(X_real),
        n_synthetic=len(X_synth),
        auroc=auroc,
        delta=2 * (auroc - 0.5),
        mmd2=mmd2,
        unit=unit,
    )


def run_oracle(real_texts: list[str], synthetic_texts: list[str], condition: str) -> OracleResult:
    X_real = np.array([features_from_text(t) for t in real_texts])
    X_synth = np.array([features_from_text(t) for t in synthetic_texts])
    return _evaluate(X_real, X_synth, condition, unit="message")


def _packet_unit(real_packets: list[Packet], synthetic_packets: list[Packet]) -> str:
    units = {p.unit for p in real_packets} | {p.unit for p in synthetic_packets}
    if len(units) != 1:
        raise ValueError(f"mixed or empty packet units in one oracle run: {units}")
    return units.pop()


def run_packet_oracle(real_packets: list[Packet], synthetic_packets: list[Packet], condition: str) -> OracleResult:
    """Same pipeline as run_oracle, scored on calibration/packetize.py
    Packets (mailbox- or group-window) via packet_features instead of
    features_from_text. Both packet lists must be the same `unit`.

    Real finding (2026-09-07), reported via run_packet_oracle_text_only
    rather than hidden: at mailbox scale, packet_features' timing/topology
    dimensions are a near-perfect giveaway on their own -- every synthetic
    mailbox packet has span_hours=mean_gap_hours=0.0 and
    n_distinct_recipients=1 (calibration/packetize.py's synthetic proxy has
    no elapsed time and only ever assigns the generic "a colleague" role),
    while real mailbox packets almost never do. That single structural
    artifact flattens AUROC to ~0.96-0.98 across every backend condition
    here, which would misrepresent the result as "adaptation does not
    help at mailbox scale" if reported alone -- it actually means the
    packetization proxy's own construction dominates the signal at this
    scale, not the generator's language quality. See
    run_packet_oracle_text_only for the ablation that isolates the latter."""
    X_real = np.array([packet_features(p) for p in real_packets])
    X_synth = np.array([packet_features(p) for p in synthetic_packets])
    return _evaluate(X_real, X_synth, condition, unit=_packet_unit(real_packets, synthetic_packets))


def run_packet_oracle_text_only(
    real_packets: list[Packet], synthetic_packets: list[Packet], condition: str
) -> OracleResult:
    """Ablation of run_packet_oracle: scores only joint-text stylometric
    features (features_from_text over packet.joint_text), dropping
    packet_features' timing/topology dimensions. Isolates whether
    mailbox/group-scale detectability reflects genuine text differences
    across backend conditions, separate from the timing/recipient-role
    artifact documented in run_packet_oracle's docstring."""
    X_real = np.array([features_from_text(p.joint_text) for p in real_packets])
    X_synth = np.array([features_from_text(p.joint_text) for p in synthetic_packets])
    unit = _packet_unit(real_packets, synthetic_packets)
    return _evaluate(X_real, X_synth, condition, unit=f"{unit}-text-only")


def packet_greeting_rate(packets: list[Packet]) -> tuple[float, int]:
    """greeting_rate over every message across a list of packets -- the
    real, clean measurement behind the mailbox-rescore stylistic-tell
    question (see greeting_rate's own docstring for why an earlier
    "strip the names" ablation attempt was a confound, replaced by this
    direct comparison instead)."""
    return greeting_rate([t for p in packets for t in p.texts])


if __name__ == "__main__":
    from calibration.packetize import (
        build_real_group_packets,
        build_real_mailbox_packets,
        build_synthetic_group_packets,
        build_synthetic_mailbox_packets,
    )

    messages_path = Path("calibration/processed/enron_messages.jsonl")
    manifest_path = Path("calibration/processed/partition_manifest.jsonl")
    dependency_groups_path = Path("calibration/processed/dependency_groups.jsonl")
    gen_path = Path("calibration/generated/controlled_realization.jsonl")
    extended_timeline_path = Path("calibration/generated/extended_timeline.jsonl")
    conditions = ["L-base", "L-arch", "L-rag", "L-lora", "L-combined"]

    real = load_real_reference(messages_path, manifest_path, "enron", "A-train", n=200)
    results = []
    for condition in conditions:
        synth = load_synthetic(gen_path, condition)
        if synth:
            results.append(run_oracle(real, synth, condition))

    real_mailboxes = build_real_mailbox_packets(messages_path, manifest_path, "enron", n=60)
    for condition in conditions:
        synth_mailboxes = build_synthetic_mailbox_packets(gen_path, condition)
        if real_mailboxes and synth_mailboxes:
            results.append(run_packet_oracle(real_mailboxes, synth_mailboxes, condition))
            results.append(run_packet_oracle_text_only(real_mailboxes, synth_mailboxes, condition))

    # Group-window: real side always available; synthetic side only once
    # simulator/evaluation/extended_timeline_realization.py's live
    # generation run has produced calibration/generated/extended_timeline.jsonl
    # (see that module's docstring -- needs a reachable HPC backend).
    real_groups = build_real_group_packets(messages_path, manifest_path, dependency_groups_path, "enron", n=60)
    for condition in conditions:
        synth_groups = build_synthetic_group_packets(extended_timeline_path, condition)
        if real_groups and synth_groups:
            results.append(run_packet_oracle(real_groups, synth_groups, condition))
            results.append(run_packet_oracle_text_only(real_groups, synth_groups, condition))

    for r in results:
        print(json.dumps(r.__dict__, indent=2))

    Path("calibration/generated/oracle_results.json").write_text(
        json.dumps([r.__dict__ for r in results], indent=2)
    )
