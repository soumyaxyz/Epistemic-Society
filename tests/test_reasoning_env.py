"""PKG_REASONING_EFFORT / PKG_REASONING_TOKENS in writer_grid.chat: set for reasoning-only backends (gpt-oss),
unset requests are byte-identical to before."""

import io
import json

from simulator.evaluation import writer_grid


def _capture(monkeypatch):
    sent = {}

    def fake_urlopen(req, timeout=0):
        sent.update(json.loads(req.data))
        out = {"choices": [{"message": {"content": "Hi Ann,\nDone.\nBo", "reasoning_content": "short plan"},
                            "finish_reason": "stop"}], "usage": {}}
        return io.BytesIO(json.dumps(out).encode())

    monkeypatch.setattr(writer_grid.urllib.request, "urlopen", fake_urlopen)
    return sent


def test_unset_leaves_request_unchanged(monkeypatch):
    monkeypatch.delenv("PKG_REASONING_EFFORT", raising=False)
    sent = _capture(monkeypatch)
    writer_grid.chat("http://x", "pkg-sim", "p", 400, 1)
    assert sent["max_tokens"] == 400 and "reasoning_effort" not in sent


def test_env_sets_effort_and_adds_reasoning_budget(monkeypatch):
    monkeypatch.setenv("PKG_REASONING_EFFORT", "low")
    monkeypatch.setenv("PKG_REASONING_TOKENS", "1000")
    sent = _capture(monkeypatch)
    res = writer_grid.chat("http://x", "pkg-sim", "p", 400, 1)
    assert sent["reasoning_effort"] == "low" and sent["max_tokens"] == 1400
    assert res["text"].startswith("Hi Ann") and res["reasoning_chars"] == len("short plan")


def test_explicit_argument_wins_over_env(monkeypatch):
    monkeypatch.setenv("PKG_REASONING_EFFORT", "low")
    sent = _capture(monkeypatch)
    writer_grid.chat("http://x", "pkg-sim", "p", 4000, 1, reasoning_effort="high")
    assert sent["reasoning_effort"] == "high" and sent["max_tokens"] == 4000
