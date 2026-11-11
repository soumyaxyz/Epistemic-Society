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
from pathlib import Path
from typing import Callable


class CacheMiss(KeyError):
    pass


class CachedChat:
    def __init__(self, path: str | Path, chat: Callable[..., dict] | None = None, replay_only: bool = False) -> None:
        self.path = Path(path)
        self.chat, self.replay_only = chat, replay_only
        self.cache: dict[str, dict] = {}
        self.hits = self.misses = 0
        if self.path.exists():
            for line in self.path.open(encoding="utf-8"):
                row = json.loads(line)
                self.cache[row["key"]] = row["response"]

    @staticmethod
    def key(model: str, prompt: str, max_tokens: int, seed: int) -> str:
        return hashlib.sha256(json.dumps([model, prompt, max_tokens, seed]).encode()).hexdigest()

    def __call__(self, url: str, model: str, prompt: str, max_tokens: int, seed: int, *a, **kw) -> dict:
        k = self.key(model, prompt, max_tokens, seed)
        if k in self.cache:
            self.hits += 1
            return self.cache[k]
        if self.replay_only or self.chat is None:
            raise CacheMiss(k)
        self.misses += 1
        res = self.chat(url, model, prompt, max_tokens, seed, *a, **kw)
        self.cache[k] = res
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": k, "model": model, "prompt": prompt, "response": res}) + "\n")
        return res
