"""LLM output cache keyed by input, for replay and counterfactual pairs.

docs/architecture.md Part 0: LLM output is not bit-reproducible on batched
serving, so every LLM input/output is logged and a run is reproduced by
replaying the log; counterfactual pairs share an output cache keyed by input
so the common prefix replays identically up to the intervention.

`CachedChat(path, chat)` has the writer_grid.chat signature. With
`replay_only=True` a cache miss raises instead of calling the endpoint.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Callable


class CacheMiss(KeyError):
    pass


class LLMUnavailable(RuntimeError):
    """The endpoint returned an error after its retries (server down, tunnel dropped)."""


def strict(chat: Callable[..., dict]) -> Callable[..., dict]:
    """Raise LLMUnavailable instead of returning an error response, so a run
    aborts (and resumes from the cache) rather than continuing on empty text."""
    def wrapped(*a, **kw):
        res = chat(*a, **kw)
        if res.get("error"):
            raise LLMUnavailable(res["error"])
        return res
    return wrapped


class CachedChat:
    def __init__(self, path: str | Path, chat: Callable[..., dict] | None = None, replay_only: bool = False,
                 raise_on_error: bool = False) -> None:
        self.path = Path(path)
        self.chat, self.replay_only, self.raise_on_error = chat, replay_only, raise_on_error
        self.cache: dict[str, dict] = {}
        self.hits = self.misses = 0
        self._lock = threading.Lock()  # deferred rendering calls from many threads
        if self.path.exists():
            for line in self.path.open(encoding="utf-8"):
                row = json.loads(line)
                self.cache[row["key"]] = row["response"]

    @staticmethod
    def key(model: str, prompt: str, max_tokens: int, seed: int, temperature: float | None = None) -> str:
        """Without an explicit temperature the key is the pre-sim-v1.1 key, so older caches still replay."""
        parts = [model, prompt, max_tokens, seed] + ([] if temperature is None else [round(float(temperature), 6)])
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def __call__(self, url: str, model: str, prompt: str, max_tokens: int, seed: int, *a, **kw) -> dict:
        k = self.key(model, prompt, max_tokens, seed, kw.get("temperature"))
        if k in self.cache:
            self.hits += 1
            return self.cache[k]
        if self.replay_only or self.chat is None:
            raise CacheMiss(k)
        self.misses += 1
        res = self.chat(url, model, prompt, max_tokens, seed, *a, **kw)
        if res.get("error"):  # never cache a failure: a rerun must retry it
            if self.raise_on_error:
                raise LLMUnavailable(res["error"])
            return res
        with self._lock:
            self.cache[k] = res
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": k, "model": model, "prompt": prompt, "response": res}) + "\n")
        return res
