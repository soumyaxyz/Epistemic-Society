"""Supervised pairs in the simulator's writer format (Tier 1b of the writer screen).

Each D_G-train pair (calibration/build_lora_data.py: the sender's own de-identified text,
with the real subject line on new mail) is joined with its claim list
(calibration/extract_claims.py --input calibration/lora_data/train.jsonl --id-field message_id
--text-field normalized_realization) and turned into
  instruction = writer_grid.sim_prompt(...)   the exact prompt the simulator sends
  completion  = the real email                ('Subject: ...' + body on new mail)
so a LoRA or full fine-tune learns to realize the simulator's request, not a different one.
Request/question claims become asks; the rest are the facts the email must convey. The
archetype's style card is included, as the simulator includes it. Pairs whose claims could
not be extracted are dropped and counted.

Run: python3 -m calibration.build_sim_sft --pairs calibration/lora_data/train.jsonl \\
       --claims calibration/lora_data/train_claims.jsonl --out calibration/lora_data/train_sim.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from simulator.evaluation.writer_grid import PERSONAS, SIM_ACT, SIM_STATUS, _FIRST, sim_prompt, style_summary

STATUS = {"new": "new", "reply": "reply", "forward": "forward", **SIM_STATUS}


def load_cards() -> dict:
    return {p.stem: json.loads(p.read_text()) for p in PERSONAS.glob("*.json")}


def sim_row(p: dict, cl: list[dict] | None, cards: dict) -> dict | None:
    """One D_G-train pair (build_lora_data / membership_audit.build_pair fields) in the simulator's writer format,
    given its extracted claims; None without claims. Also used for membership-audit non-members."""
    if not cl:
        return None
    rng = random.Random(p["message_id"])
    sender, *rec = rng.sample(_FIRST, 2 + (rng.random() < 0.3))
    status = STATUS.get(p["status"], "new")
    card = cards.get(p["archetype"])
    instr = sim_prompt(status, SIM_ACT.get(p["act"], p["act"]), sender, rec,
                       [c["text"] for c in cl if c.get("act") not in ("request", "question")],
                       [c["text"] for c in cl if c.get("act") in ("request", "question")],
                       style=style_summary(card) if card else None)
    target = p["normalized_realization"]
    if status != "new" and target.startswith("Subject:"):
        target = target.split("\n\n", 1)[-1]
    return {"message_id": p["message_id"], "archetype": p["archetype"], "status": status,
            "instruction": instr, "completion": target}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--claims", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    claims = {}
    for l in a.claims.open(encoding="utf-8"):
        c = json.loads(l)
        if c.get("note") == "ok" and c.get("claims"):
            claims[c["message_id"]] = c["claims"]
    cards = load_cards()
    n = dropped = 0
    with a.out.open("w", encoding="utf-8") as f:
        for l in a.pairs.open(encoding="utf-8"):
            p = json.loads(l)
            row = sim_row(p, claims.get(p.get("message_id")), cards)
            if row is None:
                dropped += 1
                continue
            f.write(json.dumps(row) + "\n")
            n += 1
    print(f"wrote {a.out}: {n} pairs ({dropped} without claims dropped)")


if __name__ == "__main__":
    main()
