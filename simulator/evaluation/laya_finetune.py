"""Fine-tune Laya on the Enron decision rows and record a run manifest.

Thin wrapper over `laya.train_cli` (the package's own training loop) so the
exact arguments, base-checkpoint revision, data checksums and the saved
checkpoint's checksum land in a manifest next to the checkpoint.

Run: python -m simulator.evaluation.laya_finetune --out DIR [--epochs 3] [extra laya-train args]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from simulator.runlog import ROOT, Run

DATA = ROOT / "calibration/decisions/laya"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="convaiinnovations/laya")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=str(DATA / "ft-natural.jsonl"), help="fine-tuning rows (calibration.export_laya)")
    a, extra = ap.parse_known_args()
    cmd = [sys.executable, "-m", "laya.train_cli", "--data", a.data, "--eval", str(DATA / "G-dev.jsonl"),
           "--out", a.out, "--base", a.base, "--epochs", str(a.epochs), "--device", "cuda", "--seed", str(a.seed), *extra]
    with Run("laya_finetune", {**vars(a), "extra_args": extra, "cmd": cmd},
             inputs=[Path(a.data), DATA / "G-dev.jsonl"], models=[a.base],
             manifest_path=Path(a.out) / "run.manifest.json") as run:
        log = Path(a.out) / "train.log"
        Path(a.out).mkdir(parents=True, exist_ok=True)
        with log.open("w") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
        run.outputs = [Path(a.out) / "model.safetensors", Path(a.out) / "rl_agent_config.json", log]
        run.notes["train_log_tail"] = log.read_text()[-3000:]


if __name__ == "__main__":
    main()
