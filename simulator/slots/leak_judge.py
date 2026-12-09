"""LeakJudge slot: which substantive factual points does a rendered email make, and what supports each?

The send-time audit (Simulation.closed_world_check) shows the judge the
email's own text (cut at the quote header, quoted lines removed, claim tags
stripped), the act's authorized claims and its own payload (a request's ask
and due time, a proposal's meeting), the sender's evidence as of the send
time, H_i(t) and B_i(t), the sender's identity and addressees, and the quoted
message every recipient sees below the email. For every substantive factual
point (a state of the world, number, date, plan or event) the judge says
whether an authorized item covers it, another evidence item supports it, the
identity or the quoted message gives it, or nothing supports it. Greetings,
pleasantries, closing offers, signatures and opinions are not points; small
talk that invents a specific fact is. A citation of the identity or the quoted
message is checked lexically (most of the point's content words must appear
there), so neither can carry a fact that is not in it. The judge never sees W:
the validator labels unsupported points (simulator/epistemics/leak_labels.py).

Two implementations, like the claim extractor:
 - RuleLeakJudge: deterministic, no network (tests, rule-mode runs). A point
   is an unquoted line, without a claim tag, that names a known claim
   lexically; its support is the matching authorized or evidence item.
 - LLMLeakJudge: an OpenAI-compatible endpoint with JSON-schema output
   (simulator/evaluation/llm_json.chat_json). Use a model from a different
   family than the writer's.
Both return {"points": [{"text", "kind", "status", "source"}], "prompt", "raw", "error"};
status is authorized | supported | form | quoted | unsupported, source the cited item id or None.
"""

from __future__ import annotations

import re
from typing import Callable, Protocol

from simulator.epistemics.leak_labels import content_words, match_claim, specific_words

KINDS = ["state", "number", "date", "plan", "event", "other_fact"]
CITE_MIN = 0.5  # share of a point's specific words that must appear in a cited identity or quoted text
CLAIM_IN = 0.6  # share of a claim's specific words that must appear in a text that covers it (as match_claim)
PAYLOAD = ("task:", "meeting:")  # authorized-item ids of the act's own payload (Simulation.act_payload_items)


def numbers(text: str | None) -> frozenset[str]:
    """Digit runs (amounts, dates, times): they carry facts, so a covering text must contain them."""
    return frozenset(re.findall(r"\d+", text or ""))


def cited_in(point: str, text: str | None, min_share: float = CITE_MIN) -> bool:
    """Whether a point's specific words (leak_labels.specific_words) appear in `text` (an identity, the quoted
    message, the act's payload) and every number in the point appears there too. A point without a specific
    word states no fact and stands when cited."""
    if not text or not numbers(point) <= numbers(text):
        return False
    p = specific_words(point)
    if not p:
        return True
    return len(p & specific_words(text)) / len(p) >= min_share


def form_status(point: str, meta: dict) -> str | None:
    """'form' or 'quoted' when the point only restates the sender's identity or the quoted message."""
    if cited_in(point, " ".join(meta.get("identity") or ())):
        return "form"
    if cited_in(point, meta.get("quoted")):
        return "quoted"
    return None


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

    @staticmethod
    def _claim_covered(line: str, cid: str | None, catalog: dict, claims: dict, payload: dict,
                       meta: dict) -> tuple[str, str | None] | None:
        """Coverage of the claim a line states: the claim authorized, or the claim's text given by the act's
        payload, the sender's identity or the quoted message (most of its specific words appear there, and
        every number of the line too)."""
        if cid is None:
            return None
        if cid in claims:
            return "authorized", cid
        text = catalog.get(cid, "")
        for status, src, cover in ([("authorized", aid, atext) for aid, atext in payload.items()]
                                   + [("form", None, " ".join(meta.get("identity") or ())),
                                      ("quoted", None, meta.get("quoted"))]):
            if cover and cited_in(text, cover, CLAIM_IN) and numbers(line) <= numbers(cover):
                return status, src
        return None

    def check(self, email, authorized, evidence, meta):
        claims = {k: v for k, v in authorized if not k.startswith(PAYLOAD)}
        payload = {k: v for k, v in authorized if k.startswith(PAYLOAD)}
        ev = dict(evidence)
        catalog = meta.get("catalog") or {}
        points = []
        for text in self._points(email, meta):
            a, _ = match_claim(text, claims)
            if a is None:  # the line only restates the act's own request or proposal
                a = next((k for k, v in payload.items() if cited_in(text, v, CLAIM_IN)), None)
            if a is not None:
                points.append({"text": text, "kind": "state", "status": "authorized", "source": a})
                continue
            cov = self._claim_covered(text, match_claim(text, catalog)[0] if catalog else None, catalog, claims,
                                      payload, meta)
            if cov is not None:
                points.append({"text": text, "kind": "state", "status": cov[0], "source": cov[1]})
                continue
            fs = form_status(text, meta)
            if fs is not None:
                points.append({"text": text, "kind": "state", "status": fs, "source": None})
                continue
            e, _ = match_claim(text, ev)
            points.append({"text": text, "kind": "state", "status": "supported" if e else "unsupported",
                           "source": e})
        return {"points": points, "prompt": None, "raw": None, "error": None}


SCHEMA = {"type": "object", "properties": {"points": {"type": "array", "items": {"type": "object", "properties": {
    "text": {"type": "string"},
    "kind": {"type": "string", "enum": KINDS},
    "source": {"type": "string"}}, "required": ["text", "kind", "source"]}}}, "required": ["points"]}

PROMPT = """You check one email for facts its sender could not have known. Below are: the claims and the request or proposal the email is AUTHORIZED to make (A-items); everything else the sender knows or believes at the moment of sending (E-items); who the sender is and whom it writes to (I-items); and the earlier message quoted below the email, which every recipient sees (Q).

List every SUBSTANTIVE FACTUAL POINT the email states: a specific state of the world, a number, a date or time, a plan or schedule, or an event (something happened, is happening, or will happen). For each point give:
- text: the point as one short sentence
- kind: state | number | date | plan | event | other_fact
- source: the id of the item that states the same fact ("A2", "E7", "I1"), "Q" if the quoted message states it, or "none" if nothing states it.

Do NOT list:
- greetings, thanks, pleasantries, wishes ("hope you are well"), opinions and feelings ("great work");
- closing offers and courtesies ("let me know if you need anything else", "happy to discuss");
- the sign-off and signature: the sender's own name, title, department, organization, phone line or address block;
- questions that only ask; the request or proposal the email itself makes, with its own deadline or meeting time (that is an A-item when listed there);
- vague remarks that name no specific project, person, number, date or event ("things are busy here", "all good on my end", "it has been a long week").
DO list small talk that states a specific fact, and any title, deadline, number or event that no item states.
Examples:
- "Hope your week is going well!" -> not a point.
- "Thanks for the update. Let me know if you have questions." -> not a point.
- "Best, Dana Ruiz / Gas Trader, Meridian Energy" -> not a point.
- "Things are moving along here." -> not a point.
- "The transition has been smooth so far." -> a point (state); source "none" unless an item says so.
- "We closed the deal at $4.2M on Tuesday." -> a point (number/event); cite the item that says so.
- "Can you send the Q3 numbers by Friday at 2 PM?" -> not a point (the email's own request).
- "As you know, the audit moved to Friday." -> a point (date), even inside a reminder.
- "As you mentioned, the audit moved to Friday." -> a point; source "Q" if the quoted message says so.
A fact is covered only if an item states the same fact; a related topic is not enough.

AUTHORIZED (A-items):
{authorized}

SENDER KNOWS OR BELIEVES (E-items):
{evidence}

SENDER AND ADDRESSEES (I-items):
{identity}

QUOTED MESSAGE (Q):
\"\"\"
{quoted}
\"\"\"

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

    def prompt(self, email: str, authorized, evidence, identity=(), quoted: str | None = None
               ) -> tuple[str, dict[str, str]]:
        ids: dict[str, str] = {}
        a_lines, e_lines = [], []
        i_lines = [f"I{k}. {text}" for k, text in enumerate(identity, 1)]
        for k, (cid, text) in enumerate(authorized, 1):
            ids[f"A{k}"] = cid
            a_lines.append(f"A{k}. {text}")
        words = content_words(email)  # most relevant evidence first, capped
        ranked = sorted(evidence, key=lambda e: (-len(content_words(e[1]) & words), e[0]))
        for k, (cid, text) in enumerate(ranked[: self.max_evidence], 1):
            ids[f"E{k}"] = cid
            e_lines.append(f"E{k}. {text}")
        return PROMPT.format(authorized="\n".join(a_lines) or "(none)", evidence="\n".join(e_lines) or "(none)",
                             identity="\n".join(i_lines) or "(none)", quoted=(quoted or "(none)")[:2500],
                             email=email[:3500]), ids

    def check(self, email, authorized, evidence, meta):
        prompt, ids = self.prompt(email, authorized, evidence, meta.get("identity") or (), meta.get("quoted"))
        r = self.chat_json(prompt, SCHEMA, url=self.url, model=self.model, max_tokens=self.max_tokens,
                           no_think=self.no_think, seed=self.seed)
        self.calls.append({"act_id": meta.get("act_id"), "attempt": meta.get("attempt"), "kind": "leak_judge",
                           "prompt": prompt, "response": {k: r.get(k) for k in ("raw", "error", "usage")}})
        if r.get("data") is None:
            return {"points": [], "prompt": prompt, "raw": r.get("raw"), "error": r.get("error") or "no data"}
        points = []
        for p in r["data"].get("points", []):
            src = (p.get("source") or "none").strip().upper()
            text = p.get("text", "")
            cid = ids.get(src)
            if cid is not None:
                status = "authorized" if src.startswith("A") else "supported"
            elif src.startswith("I") or src == "Q":
                # a citation of the identity or the quoted message stands only if the point is in it
                status = form_status(text, meta) or "unsupported"
            else:
                status = "unsupported"
            points.append({"text": text, "kind": p.get("kind", "other_fact"), "status": status,
                           "source": cid, **({"cited": src} if cid is None and src != "NONE" else {})})
        return {"points": points, "prompt": prompt, "raw": r.get("raw"), "error": None}
