"""Source-oracle controls for E3/E4 (manuscript §5.2: "Real-versus-real
packets are negative controls; template mail, shuffled timestamps or
recipients, destroyed threads, and uncalibrated generation are positive
controls. Earlier-versus-later real data measures natural drift.";
§6.2 placeholders for the control AUROCs).

Everything here is real Enron data perturbed or re-split; no generator is
involved, so it runs locally. Same auditor as Table 4
(source_oracle._evaluate: z-scored packet features, 5-fold logistic
regression, AUROC plus RBF MMD^2), same packet builders
(calibration/packetize.py), D_A-train for everything except drift. D_final
is never read.

Controls:
  negative  real vs real -- A-train mailbox packets split into two halves
            by sender (no identity crosses the split), repeated over
            random sender partitions. Should sit near AUROC 0.5; its spread
            is the auditor's noise floor at this n.
  drift     earlier vs later real -- G-dev mailbox packets vs A-train
            mailbox packets. Both are real; A-train is the later slice.
  positive  one half of the A-train packets (by sender) perturbed, the
            other half left real:
              timestamps  each message's timestamp replaced by one drawn
                          from the pooled timestamps of the whole set
              recipients  each message's recipients replaced by those of
                          a random message from the pooled set
              template    every body replaced by one fixed short template
              threads     (group unit) each group's messages replaced by
                          the same number of messages drawn from other
                          groups -- reply/quote structure destroyed
            Uncalibrated generation (L-base) is the fifth positive control;
            its numbers are Table 4's L-base row and are not re-run here.
"""

from __future__ import annotations

import json
import random
import statistics
from dataclasses import replace
from pathlib import Path

import numpy as np

from calibration.packetize import Packet, build_real_group_packets, build_real_mailbox_packets
from simulator.evaluation.source_oracle import _evaluate, features_from_text, packet_features

ROOT = Path(__file__).resolve().parents[2]
MESSAGES = ROOT / "calibration/processed/enron_messages.jsonl"
MANIFEST = ROOT / "calibration/processed/partition_manifest.jsonl"
GROUPS = ROOT / "calibration/processed/dependency_groups.jsonl"
TEMPLATE = "Hi,\n\nPlease see the attached update and let me know if you have questions.\n\nThanks"


def _sender(p: Packet) -> str:
    return p.packet_id.split(":")[2]


def _split_by_sender(packets: list[Packet], rng: random.Random) -> tuple[list[Packet], list[Packet]]:
    senders = sorted({_sender(p) for p in packets})
    rng.shuffle(senders)
    half = set(senders[: len(senders) // 2])
    return [p for p in packets if _sender(p) in half], [p for p in packets if _sender(p) not in half]


def _score(a: list[Packet], b: list[Packet], label: str, text_only: bool = False) -> dict:
    feat = (lambda p: features_from_text(p.joint_text)) if text_only else packet_features
    r = _evaluate(np.array([feat(p) for p in a]), np.array([feat(p) for p in b]), label, unit="mailbox")
    return {"control": label, "n_a": r.n_real, "n_b": r.n_synthetic, "auroc": r.auroc, "delta": r.delta, "mmd2": r.mmd2}


def _perturb_timestamps(packets: list[Packet], rng: random.Random) -> list[Packet]:
    pool = [t for p in packets for t in p.timestamps if t]
    return [replace(p, timestamps=tuple(rng.choice(pool) for _ in p.timestamps)) for p in packets]


def _perturb_recipients(packets: list[Packet], rng: random.Random) -> list[Packet]:
    pool = [r for p in packets for r in p.recipients]
    return [replace(p, recipients=tuple(rng.choice(pool) for _ in p.recipients)) for p in packets]


def _template(packets: list[Packet]) -> list[Packet]:
    return [replace(p, texts=tuple(TEMPLATE for _ in p.texts)) for p in packets]


def _destroy_threads(groups: list[Packet], rng: random.Random) -> list[Packet]:
    """Each group keeps its size but its messages come from other groups."""
    pool = [(g.packet_id, t, r, ts) for g in groups for t, r, ts in zip(g.texts, g.recipients, g.timestamps)]
    out = []
    for g in groups:
        donors = [m for m in pool if m[0] != g.packet_id]
        picks = rng.sample(donors, g.n_messages)
        out.append(replace(g, texts=tuple(m[1] for m in picks), recipients=tuple(m[2] for m in picks),
                           timestamps=tuple(m[3] for m in picks)))
    return out


def run_controls(n_packets: int = 600, n_groups: int = 400, n_neg_repeats: int = 20, seed: int = 0) -> dict:
    rng = random.Random(seed)
    a_train = build_real_mailbox_packets(MESSAGES, MANIFEST, "enron", split="A-train", n=n_packets, seed=seed)
    g_dev = build_real_mailbox_packets(MESSAGES, MANIFEST, "enron", split="G-dev", n=n_packets, seed=seed)

    negatives = []
    for k in range(n_neg_repeats):
        x, y = _split_by_sender(a_train, random.Random(seed + 1 + k))
        negatives.append(_score(x, y, f"real-vs-real#{k}"))
    neg_aurocs = [r["auroc"] for r in negatives]

    real_half, pert_half = _split_by_sender(a_train, rng)
    positives = [
        _score(real_half, _perturb_timestamps(pert_half, rng), "shuffled timestamps"),
        _score(real_half, _perturb_recipients(pert_half, rng), "shuffled recipients"),
        _score(real_half, _template(pert_half), "template mail"),
    ]
    groups = build_real_group_packets(MESSAGES, MANIFEST, GROUPS, "enron", split="A-train", n=n_groups, seed=seed)
    g_real, g_pert = groups[: len(groups) // 2], groups[len(groups) // 2:]
    positives.append(_score(g_real, _destroy_threads(g_pert, rng), "destroyed threads (group unit)"))

    drift = [
        _score(g_dev, a_train, "earlier (G-dev) vs later (A-train)"),
        _score(g_dev, a_train, "earlier vs later, text-only", text_only=True),
    ]
    return {
        "corpus": "enron",
        "unit": "mailbox (30-day windows, >=3 messages) unless noted",
        "auditor": "source_oracle._evaluate: z-scored packet features, 5-fold logistic regression",
        "n_a_train_packets": len(a_train),
        "n_g_dev_packets": len(g_dev),
        "n_group_packets": len(groups),
        "negative_control": {
            "repeats": n_neg_repeats,
            "auroc_mean": statistics.fmean(neg_aurocs),
            "auroc_min": min(neg_aurocs),
            "auroc_max": max(neg_aurocs),
            "runs": negatives,
        },
        "positive_controls": positives,
        "drift": drift,
    }


if __name__ == "__main__":
    import sys

    payload = json.dumps(run_controls(), indent=1)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(payload)
    else:
        print(payload)
