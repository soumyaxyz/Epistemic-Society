"""Prompt-based LLM baseline for the who-knew-what-when benchmark.

Sends each item's prompt to an OpenAI-compatible chat endpoint (vLLM in a
Slurm job), parses the JSON answer, and writes predictions JSONL
(item_id, label, path, rationale, raw output, usage). Temperature 0.

  python -m simulator.benchmark.llm --items items.jsonl --out preds.jsonl \
      --model-label qwen3-32b [--no-think] [--reasoning-effort low] [--max-tokens 600]

Model quirks: --no-think for Qwen3 (chat_template_kwargs.enable_thinking=false);
--reasoning-effort low and a 4000-token budget for gpt-oss; outputs pass
through writer_grid.normalize_output (undecoded byte-level BPE, <think> blocks).
Stdlib only, so it runs inside the vLLM container.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

LABELS = ("KNEW", "DID_NOT_KNOW", "UNDETERMINABLE_FROM_VIEW")  # = tasks.LABELS; no import (container has no yaml)
LABEL_RE = re.compile(r"(KNEW|DID_NOT_KNOW|UNDETERMINABLE_FROM_VIEW|UNDETERMINABLE)")


def http_chat(url: str, model: str, prompt: str, max_tokens: int, no_think: bool = False,
              reasoning_effort: str | None = None, timeout: int = 900) -> dict:
    from simulator.evaluation.writer_grid import normalize_output
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "seed": 0}
    if no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    payload, err = json.dumps(body).encode(), None
    for attempt in range(5):
        try:
            t0 = time.time()
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read())
            msg = out["choices"][0]["message"]
            raw = msg.get("content") or ""
            text, rc = normalize_output(raw)
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            return {"text": text, "raw": raw if text != raw.strip() else None, "usage": out.get("usage", {}),
                    "finish": out["choices"][0].get("finish_reason"), "reasoning_chars": len(reasoning) + rc,
                    "latency": round(time.time() - t0, 2)}
        except Exception as e:  # noqa: BLE001
            err = repr(e)
            time.sleep(min(30, 2 ** attempt))
    return {"text": "", "error": err}


def parse_answer(text: str) -> dict:
    """Last JSON object in the text with a recognizable label; falls back to a bare label token."""
    text = text or ""
    cands = []
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                cands.append(text[start:i + 1])
    for c in reversed(cands):
        try:
            d = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and "label" in d:
            lab = str(d.get("label", "")).strip().upper().replace(" ", "_")
            if lab == "UNDETERMINABLE":
                lab = "UNDETERMINABLE_FROM_VIEW"
            path = d.get("path") or []
            if isinstance(path, str):
                path = re.findall(r"m\d{3}", path)
            return {"label": lab if lab in LABELS else "INVALID", "path": [str(x) for x in path if x],
                    "rationale": str(d.get("rationale", ""))[:500], "parsed": "json"}
    m = LABEL_RE.findall(text)
    if m:
        lab = m[-1] if m[-1] != "UNDETERMINABLE" else "UNDETERMINABLE_FROM_VIEW"
        return {"label": lab, "path": re.findall(r"m\d{3}", text), "rationale": "", "parsed": "token"}
    return {"label": "INVALID", "path": [], "rationale": "", "parsed": "none"}


def run(items: list[dict], chat: Callable[[str], dict], workers: int = 32, done: dict | None = None,
        sink=None) -> list[dict]:
    done = done or {}
    todo = [it for it in items if it["item_id"] not in done]

    def one(it):
        res = chat(it["prompt"])
        ans = parse_answer(res.get("text", ""))
        return {"item_id": it["item_id"], **ans, "text": res.get("text", ""), "raw": res.get("raw"),
                "usage": res.get("usage"), "finish": res.get("finish"), "error": res.get("error"),
                "reasoning_chars": res.get("reasoning_chars")}

    out = list(done.values())
    with ThreadPoolExecutor(workers) as ex:
        for r in ex.map(one, todo):
            out.append(r)
            if sink is not None:
                sink.write(json.dumps(r) + "\n")
                sink.flush()
    return out


def main(argv=None):
    from simulator.runlog import Run
    ap = argparse.ArgumentParser(prog="python -m simulator.benchmark.llm")
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="predictions JSONL (raw model output: do not commit)")
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--hf-model", default=None, help="HF id, recorded in the manifest")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--served-name", default="pkg-sim")
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    items = [json.loads(l) for l in a.items.open(encoding="utf-8")]
    if a.limit:
        items = items[:a.limit]
    done = {}
    if a.out.exists():  # resume
        for l in a.out.open(encoding="utf-8"):
            r = json.loads(l)
            if not r.get("error"):
                done[r["item_id"]] = r
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    with Run("benchmark_llm", cfg, inputs=[a.items], models=[a.hf_model] if a.hf_model else [],
             manifest_path=a.out.with_suffix(".manifest.json")) as run_:
        chat = lambda p: http_chat(a.url, a.served_name, p, a.max_tokens, a.no_think, a.reasoning_effort)  # noqa: E731
        a.out.parent.mkdir(parents=True, exist_ok=True)
        rows_keep = list(done.values())
        with a.out.open("w", encoding="utf-8") as f:
            for r in rows_keep:
                f.write(json.dumps(r) + "\n")
            preds = run(items, chat, a.workers, done, sink=f)
        from collections import Counter
        run_.outputs = [a.out]
        run_.metrics = {"n": len(preds), "labels": dict(Counter(p["label"] for p in preds)),
                        "errors": sum(1 for p in preds if p.get("error")),
                        "parsed": dict(Counter(p.get("parsed") for p in preds)),
                        "finish": dict(Counter(p.get("finish") for p in preds)),
                        "prompt_tokens_max": max((p.get("usage") or {}).get("prompt_tokens", 0) for p in preds)}
        print(json.dumps(run_.metrics))


if __name__ == "__main__":
    main()
