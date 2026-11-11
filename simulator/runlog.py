"""Run manifests: every experiment run records enough to be rerun or reused.

A manifest is a JSON file written next to a run's outputs (and indexed in
results/runs/index.jsonl). It records:
  - what ran: kind, command line, full config/arguments, code commit (+ dirty flag)
  - where: host, Slurm job id/partition/node, GPU model, Python and package versions
  - with what: model ids with their exact Hugging Face snapshot revision,
    serving settings, and sha256 of every input file
  - what came out: output paths with sha256 and size, counts, timings, metrics

Standard library only, so it works inside the vLLM container on the HPC cluster.
On scratch there is no .git; the sync step writes CODE_VERSION (commit, dirty
flag, sync time) at the code root, and this module reads it.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path, limit_mb: int = 2048) -> str | None:
    p = Path(path)
    if not p.is_file() or p.stat().st_size > limit_mb * 2**20:
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_version() -> dict:
    vf = ROOT / "CODE_VERSION"
    if vf.exists():
        return json.loads(vf.read_text())
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                                             text=True).strip())
        branch = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
        return {"commit": commit, "dirty": dirty, "branch": branch}
    except Exception:  # noqa: BLE001
        return {"commit": None}


def hf_revision(model_id: str) -> str | None:
    """Exact snapshot hash of a model in the local HF cache (what vLLM actually loaded)."""
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    ref = home / "hub" / ("models--" + model_id.replace("/", "--")) / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


def gpu_name() -> str | None:
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                       text=True, timeout=10).strip().replace("\n", "; ")
    except Exception:  # noqa: BLE001
        return None


def environment() -> dict:
    pk = {}
    for mod in ("numpy", "sklearn", "torch", "transformers", "vllm", "laya", "simpy"):
        m = sys.modules.get(mod)
        if m is not None:
            pk[mod] = getattr(m, "__version__", None)
    return {"host": socket.gethostname(), "python": platform.python_version(), "packages": pk,
            "slurm": {k: os.environ[k] for k in ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION",
                                                 "SLURM_JOB_NODELIST", "SLURM_GPUS_ON_NODE") if k in os.environ},
            "gpu": gpu_name(), "env_settings": {k: v for k, v in os.environ.items() if k.startswith("PKG_")}}


class Run:
    """with Run("writer_grid", config, inputs=[...]) as run: ...; run.outputs/metrics filled in the body."""

    def __init__(self, kind: str, config: dict, inputs: list | None = None, models: list[str] | None = None,
                 manifest_path: Path | None = None, index: bool = True):
        self.index = index  # False: don't append to results/runs/index.jsonl (tests, scratch runs)
        self.kind, self.config = kind, config
        self.inputs = [Path(p) for p in (inputs or [])]
        self.models = models or []
        self.outputs: list[Path] = []
        self.metrics: dict = {}
        self.notes: dict = {}
        self.manifest_path = Path(manifest_path) if manifest_path else None
        self.started = time.time()
        self.run_id = f"{kind}-{time.strftime('%Y%m%dT%H%M%S')}-{os.environ.get('SLURM_JOB_ID', os.getpid())}"

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.write(status="failed" if exc_type else "ok", error=repr(exc) if exc else None)
        return False

    def write(self, status: str = "ok", error: str | None = None) -> Path:
        m = {"run_id": self.run_id, "kind": self.kind, "status": status, "error": error,
             "started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(self.started)),
             "wall_seconds": round(time.time() - self.started, 1),
             "command": " ".join(sys.argv), "config": self.config, "code": code_version(),
             "models": {mid: hf_revision(mid) for mid in self.models}, "environment": environment(),
             "inputs": {str(p): sha256(p) for p in self.inputs},
             "outputs": {str(p): {"sha256": sha256(p), "bytes": p.stat().st_size if p.exists() else None}
                         for p in self.outputs},
             "metrics": self.metrics, "notes": self.notes}
        path = self.manifest_path or (ROOT / "results/runs" / f"{self.run_id}.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(m, indent=1, default=str))
        if not self.index:
            return path
        idx = ROOT / "results/runs/index.jsonl"
        idx.parent.mkdir(parents=True, exist_ok=True)
        with idx.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": self.run_id, "kind": self.kind, "status": status,
                                "manifest": str(path), "started": m["started"]}) + "\n")
        return path
