"""Simulation run directories -> writer-grid jsonl rows, for the post-hoc audits.

copy_audit_writer_grid (and anything else that reads results/writer_grid*/<model>.jsonl) takes rows of the form
{"model", "arm", "content": "sim", "text", "subject", ...}. A simulation run (simulator.generate --out DIR) writes
mailboxes/<person>/messages.jsonl instead. This module reads every sent message of a run once (from the sender's
sent folder, deduplicated by Message-ID across mailboxes) and writes one row per message, so the audits read
simulation corpora without change.

A path is either a run (it holds mailboxes/) or a directory of runs (seed1000/, seed1001/, ...).

Run: python -m simulator.evaluation.rundir_to_jsonl results/phase2_v14/meridian/qwen3-32b \\
       --model qwen3-32b --arm meridian --out results/phase2_v14/_grid/meridian/qwen3-32b.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def runs_under(path: Path) -> list[Path]:
    """The run directories at or directly under `path`, sorted."""
    path = Path(path)
    if (path / "mailboxes").is_dir():
        return [path]
    return sorted(p.parent for p in path.glob("*/mailboxes") if p.is_dir())


def sent_messages(run: Path):
    """Each sent message of one run once, in mailbox then file order."""
    seen: set[str] = set()
    for box in sorted((run / "mailboxes").glob("*/messages.jsonl")):
        with box.open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d.get("folder") != "sent":
                    continue
                mid = d.get("message_id") or f"{box.parent.name}:{len(seen)}"
                if mid in seen:
                    continue
                seen.add(mid)
                yield box.parent.name, d


def rows(paths, model: str, arm: str):
    for p in paths:
        for run in runs_under(Path(p)):
            for mailbox, d in sent_messages(run):
                text = d.get("body") or ""
                if not text.strip():
                    continue
                yield {"model": model, "arm": arm, "content": "sim", "run": run.name, "mailbox": mailbox,
                       "message_id": d.get("message_id"), "date": d.get("date"),
                       "subject": d.get("subject") or "", "text": text}


def convert(paths, model: str, arm: str, out: Path) -> int:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for r in rows(paths, model, arm):
            f.write(json.dumps(r) + "\n")
            n += 1
    return n


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.evaluation.rundir_to_jsonl")
    ap.add_argument("paths", type=Path, nargs="+", help="run directories, or directories of runs")
    ap.add_argument("--model", required=True, help="row label (the writer backend)")
    ap.add_argument("--arm", default="sim", help="row arm (e.g. the world)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    runs = [r for p in a.paths for r in runs_under(p)]
    if not runs:
        raise SystemExit(f"no run directories (with mailboxes/) under {[str(p) for p in a.paths]}")
    n = convert(a.paths, a.model, a.arm, a.out)
    print(json.dumps({"out": str(a.out), "runs": len(runs), "rows": n}))


if __name__ == "__main__":
    main()
