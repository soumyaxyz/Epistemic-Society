"""LeakJudge slot: which substantive factual points does a rendered email make, and what supports each?

The send-time audit (Simulation.closed_world_check) shows the judge the
email's own text (quoted lines removed, claim tags stripped), the act's
authorized claims, and the sender's evidence as of the send time, H_i(t) and
B_i(t). For every substantive factual point (a state of the world, number,
date, plan or event) the judge says whether an authorized claim covers it,
another evidence item supports it, or nothing supports it. Greetings,
pleasantries and opinions are not points; small talk that invents a fact is.
The judge never sees W: the validator labels unsupported points
(simulator/epistemics/leak_labels.py).

Two implementations, like the claim extractor:
 - RuleLeakJudge: deterministic, no network (tests, rule-mode runs). A point
   is an unquoted line, without a claim tag, that names a known claim
   lexically; its support is the matching authorized or evidence item.
 - LLMLeakJudge: an OpenAI-compatible endpoint with JSON-schema output
   (simulator/evaluation/llm_json.chat_json). Use a model from a different
   family than the writer's.
Both return {"points": [{"text", "kind", "status", "source"}], "prompt", "raw", "error"};
status is authorized | supported | unsupported, source the cited item id or None.
"""

from __future__ import annotations

from typing import Callable, Protocol

from simulator.epistemics.leak_labels import content_words, match_claim

KINDS = ["state", "number", "date", "plan", "event", "other_fact"]


class LeakJudge(Protocol):
    name: str

    def check(self, email: str, authorized: list[tuple[str, str]], evidence: list[tuple[str, str]],
              meta: dict) -> dict: ...


class RuleLeakJudge:
    """Deterministic judge. `meta["catalog"]` (claim id -> text, the world's claims) lets it recognize
    a line that states a known claim; `points_fn(email, meta)` overrides point finding (test fakes)."""

    name = "rule"

    def __init__(self, points_fn: Callable[[str, dict], list[str]] | None = None) -> None:
        self.points_fn = points_fn

    def _points(self, email: str, meta: dict) -> list[str]:
        if self.points_fn is not None:
            return list(self.points_fn(email, meta))
        catalog = meta.get("catalog") or {}
        out = []
        for line in email.splitlines():
            line = line.strip()
            if line and match_claim(line, catalog)[0] is not None:
                out.append(line)
        return out

    def check(self, email, authorized, evidence, meta):
        auth, ev = dict(authorized), dict(evidence)
        points = []
        for text in self._points(email, meta):
            a, _ = match_claim(text, auth)
            if a is not None:
                points.append({"text": text, "kind": "state", "status": "authorized", "source": a})
                continue
            e, _ = match_claim(text, ev)
            points.append({"text": text, "kind": "state", "status": "supported" if e else "unsupported",
                           "source": e})
        return {"points": points, "prompt": None, "raw": None, "error": None}


SCHEMA = {"type": "object", "properties": {"points": {"type": "array", "items": {"type": "object", "properties": {
    "text": {"type": "string"},
    "kind": {"type": "string", "enum": KINDS},
    "source": {"type": "string"}}, "required": ["text", "kind", "source"]}}}, "required": ["points"]}

PROMPT = """You check one email for facts its sender could not have known. Below are the claims the email is AUTHORIZED to state (A-items) and everything else the sender knows or believes at the moment of sending (E-items).

List every SUBSTANTIVE FACTUAL POINT the email states: a state of the world, a number, a date or time, a plan or schedule, or an event (something happened, is happening, or will happen). For each point give:
- text: the point as one short sentence
- kind: state | number | date | plan | event | other_fact
- source: the id of the A- or E-item that states the same fact (e.g. "A2" or "E7"), or "none" if no item states it.

Do NOT list: greetings, thanks, pleasantries, sign-offs, wishes ("hope you are well"), opinions and feelings ("great work"), questions that only ask, requests, or offers. DO list small talk that invents a fact.
Examples:
- "Hope your week is going well!" -> not a point.
- "Thanks for the update." -> not a point.
- "The transition has been smooth so far." -> a point (state); source "none" unless an item says so.
- "We closed the deal at $4.2M on Tuesday." -> a point (number/event); cite the item that says so.
- "Can you send the Q3 numbers?" -> not a point (a request).
- "As you know, the audit moved to Friday." -> a point (date), even inside a reminder.
A fact is covered only if an item states the same fact; a related topic is not enough.

AUTHORIZED (A-items):
{authorized}

SENDER KNOWS OR BELIEVES (E-items):
{evidence}

EMAIL:
\"\"\"
{email}
\"\"\"
"""


class LLMLeakJudge:
    name = "llm"

    def __init__(self, url: str, model: str, *, chat_json: Callable[..., dict] | None = None,
                 no_think: bool = True, seed: int = 0, max_tokens: int = 1200, max_evidence: int = 60) -> None:
        self.url, self.model, self.no_think, self.seed = url, model, no_think, seed
        self.max_tokens, self.max_evidence = max_tokens, max_evidence
        if chat_json is None:
            from simulator.evaluation.llm_json import chat_json as _cj
            chat_json = _cj
        self.chat_json = chat_json
        self.calls: list[dict] = []

    def prompt(self, email: str, authorized, evidence) -> tuple[str, dict[str, str]]:
        ids: dict[str, str] = {}
        a_lines, e_lines = [], []
        for k, (cid, text) in enumerate(authorized, 1):
            ids[f"A{k}"] = cid
            a_lines.append(f"A{k}. {text}")
        words = content_words(email)  # most relevant evidence first, capped
        ranked = sorted(evidence, key=lambda e: (-len(content_words(e[1]) & words), e[0]))
        for k, (cid, text) in enumerate(ranked[: self.max_evidence], 1):
            ids[f"E{k}"] = cid
            e_lines.append(f"E{k}. {text}")
        return PROMPT.format(authorized="\n".join(a_lines) or "(none)", evidence="\n".join(e_lines) or "(none)",
                             email=email[:3500]), ids

    def check(self, email, authorized, evidence, meta):
        prompt, ids = self.prompt(email, authorized, evidence)
        r = self.chat_json(prompt, SCHEMA, url=self.url, model=self.model, max_tokens=self.max_tokens,
                           no_think=self.no_think, seed=self.seed)
        self.calls.append({"act_id": meta.get("act_id"), "attempt": meta.get("attempt"), "kind": "leak_judge",
                           "prompt": prompt, "response": {k: r.get(k) for k in ("raw", "error", "usage")}})
        if r.get("data") is None:
            return {"points": [], "prompt": prompt, "raw": r.get("raw"), "error": r.get("error") or "no data"}
        points = []
        for p in r["data"].get("points", []):
            src = (p.get("source") or "none").strip().upper()
            cid = ids.get(src)
            status = "unsupported" if cid is None else ("authorized" if src.startswith("A") else "supported")
            points.append({"text": p.get("text", ""), "kind": p.get("kind", "other_fact"), "status": status,
                           "source": cid})
        return {"points": points, "prompt": prompt, "raw": r.get("raw"), "error": None}
