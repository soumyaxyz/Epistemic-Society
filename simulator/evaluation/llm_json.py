"""Minimal stdlib client for schema-constrained JSON from a vLLM OpenAI endpoint.

Temperature 0, vLLM guided decoding via response_format=json_schema, thinking
off for Qwen3-style models. Used by the claim extractor and the closed-world
scorer; stdlib only so it runs inside the vLLM container on a compute node.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8000/v1/chat/completions"


def chat_json(prompt: str, schema: dict, *, url: str = DEFAULT_URL, model: str = "pkg-sim",
              max_tokens: int = 1500, no_think: bool = True, seed: int = 0, system: str | None = None) -> dict:
    """Return {'data': parsed-or-None, 'raw': str, 'error': str|None, 'usage': dict}."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": model, "messages": msgs, "max_tokens": max_tokens, "temperature": 0, "seed": seed,
            "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}}
    if no_think and os.environ.get("PKG_TOKENIZER_MODE", "auto") != "mistral":  # see writer_grid.template_kwargs_ok
        body["chat_template_kwargs"] = {"enable_thinking": False}
    # judge-model overrides for reasoning models (gpt-oss): bound the trace and leave room for the answer
    if os.environ.get("PKG_JUDGE_REASONING_EFFORT"):
        body["reasoning_effort"] = os.environ["PKG_JUDGE_REASONING_EFFORT"]
    if os.environ.get("PKG_JUDGE_MAX_TOKENS"):
        body["max_tokens"] = int(os.environ["PKG_JUDGE_MAX_TOKENS"])
    payload, err, raw = json.dumps(body).encode(), None, ""
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                out = json.loads(r.read())
            raw = out["choices"][0]["message"].get("content") or ""
            return {"data": json.loads(raw), "raw": raw, "error": None, "usage": out.get("usage", {}),
                    "finish": out["choices"][0].get("finish_reason")}
        except Exception as e:  # noqa: BLE001
            err = repr(e)
            time.sleep(min(30, 2 ** attempt))
    return {"data": None, "raw": raw, "error": err, "usage": {}}
