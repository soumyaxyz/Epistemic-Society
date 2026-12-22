"""Reader slot: what does THIS recipient take from an email it reads?

Email text
carries no claim tags. The harness keeps the record of what each message was
meant to convey (`message.meta["claims"]`, `["refs"]`, copied from its act),
and each recipient, at its own check-in, reads the real text with a reader
model. What the reader takes away is the acquisition:
 - understood claims, acquired as testimony from the sender via the message;
 - inferred claims (implicature), acquired in derivation mode;
 - other statements: things the reader took away that match no claim in the
   record (`ReadResult.other`). The engine registers each as an ordinary
   proposition the recipient now holds, with provenance; nothing labels it a
   misunderstanding (D3).

 - `IdentityReader` (rule/test mode): understood = the record's claims,
   mentioned = the record's refs; inferred = the author-supplied implicature
   table applied to what was understood. Speech act and task come from the
   message's structured meta.
 - `NoisyReader`: wraps a reader and replaces each understood claim with a
   distorted version of its content with a seeded probability: a channel
   noise model for untracked channels and tests (email carries none, D4).
 - `LLMReader`: the recipient's LLM reader; candidates come from the record.
   `LLMReader.conveys` is the same reading done neutrally at render time:
   does the text state every claim in the record (D4)?
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Callable, Protocol

from simulator.channels.email import Message, unquoted


def record_claims(message: Message) -> list[str]:
    """The claims the harness recorded for a message (its act's intended claims)."""
    return list(dict.fromkeys((message.meta or {}).get("claims") or ()))


def record_refs(message: Message) -> list[str]:
    return list(dict.fromkeys((message.meta or {}).get("refs") or ()))


@dataclass
class ReaderView:
    agent_id: str
    known: set[str]  # H_i(t) claim ids
    believed: set[str]  # B_i(t)
    commitments: list  # C_i(t)
    claim_text: Callable[[str], str | None]  # content of claims the reader knows (None otherwise)
    implicatures: dict[str, list[str]] = field(default_factory=dict)  # author-supplied "A implies B"
    # content of a claim in the message's record (the LLM reader's candidates; never shown as ids)
    record_text: Callable[[str], str | None] = lambda c: None


@dataclass
class ReadResult:
    understood: list[str] = field(default_factory=list)
    mentioned: list[str] = field(default_factory=list)
    inferred: list[str] = field(default_factory=list)
    # statements the reader took away that match no claim in the record:
    # (claim the reader believes it is reading about, or None; the content it took away)
    other: list[tuple[str | None, str]] = field(default_factory=list)
    perceived_act: str | None = None
    task: dict | None = None
    meeting: dict | None = None
    reader: str = "identity"


class Reader(Protocol):
    name: str

    def read(self, message: Message, view: ReaderView) -> ReadResult: ...


def _implied(understood: list[str], view: ReaderView) -> list[str]:
    out: list[str] = []
    for c in understood:
        for d in view.implicatures.get(c, []):
            if d not in understood and d not in out:
                out.append(d)
    return out


class IdentityReader:
    name = "identity"

    def read(self, message: Message, view: ReaderView) -> ReadResult:
        understood = record_claims(message)
        mentioned = [c for c in record_refs(message) if c not in understood]
        return ReadResult(understood=understood, mentioned=mentioned, inferred=_implied(understood, view),
                          perceived_act=message.meta.get("speech_act"), task=message.meta.get("task"),
                          meeting=message.meta.get("meeting"), reader=self.name)


class NoisyReader:
    """Channel noise: each understood claim is taken away distorted with
    probability `p_misread`, seeded by (seed, reader, message): the reader
    holds a distorted version of the claim's content (a shifted number or a
    negation, `distort_text`) instead, which the engine registers as an
    ordinary proposition the reader holds (D3). For untracked channels and
    tests; email carries no misunderstanding (D4)."""

    def __init__(self, base: Reader | None = None, p_misread: float = 0.05, seed: int = 0) -> None:
        self.base = base or IdentityReader()
        self.p, self.seed = p_misread, seed
        self.name = f"noisy({self.base.name},{p_misread})"

    def read(self, message: Message, view: ReaderView) -> ReadResult:
        res = self.base.read(message, view)
        rng = random.Random(f"{self.seed}:{view.agent_id}:{message.message_id}")
        kept: list[str] = []
        for c in res.understood:
            if rng.random() < self.p:
                sentence = view.record_text(c)
                res.other.append((c, distort_text(sentence, rng) if sentence else "(as understood) " + _distort(c, rng)))
            else:
                kept.append(c)
        res.understood = kept
        res.inferred = _implied(kept, view)
        return res


_OPENER = re.compile(r"^(FYI:|Quick update:|Heads up:|For your awareness:|Passing this along:|Here's what I have:|"
                     r"To answer your question:|On your question:|Sure,|Re:)\s*", re.I)
_NEGATIONS = [(" is ", " is not "), (" are ", " are not "), (" will ", " will not "), (" has ", " has not "),
              (" have ", " have not "), (" was ", " was not "), (" needs ", " no longer needs "),
              (" requires ", " no longer requires ")]


def claim_sentence(body: str, claim_id: str) -> str | None:
    """The text the message itself uses for an asserted claim: the stretch of
    its (unquoted) line before the claim's tag, without other tags or a
    template opener. None if the tag is absent."""
    tag = f"[#{claim_id}]"
    for line in unquoted(body).splitlines():
        if tag in line:
            before = re.sub(r"\[[#?][^\]]+\]", "|", line.split(tag)[0]).split("|")[-1]
            before = re.split(r"(?<=[.!?])\s+", before.strip())[-1] if before.strip() else ""
            before = _OPENER.sub("", before).strip()
            return before or None
    return None


def distort_text(sentence: str, rng: random.Random) -> str:
    """A plausible misreading of a sentence: one number shifted, else a
    negation inserted, else the whole statement negated."""
    nums = list(re.finditer(r"\d+", sentence))
    if nums:
        m = rng.choice(nums)
        n = int(m.group())
        if n <= 31:
            new = max(1, n + rng.choice([-3, -2, -1, 1, 2, 3]))
            new = new if new != n else n + 1
        else:
            new = n + rng.choice([-1, 1]) * max(1, n // 5)
        return sentence[:m.start()] + str(new) + sentence[m.end():]
    padded = f" {sentence} "
    for a, b in _NEGATIONS:  # an already negated sentence is misread as its positive
        if b in padded:
            return padded.replace(b, a, 1).strip()
    for a, b in _NEGATIONS:
        if a in padded:
            return padded.replace(a, b, 1).strip()
    return "It is not the case that " + sentence[:1].lower() + sentence[1:]


def _distort(claim_id: str, rng: random.Random) -> str:
    return rng.choice(["the opposite of", "an earlier version of", "a garbled version of",
                       "something different from"]) + f" [{claim_id}]"


_WORD = re.compile(r"[a-z0-9$%]+")
_STOP = {"the", "and", "for", "from", "with", "this", "that", "was", "were", "are", "has", "have", "had", "will",
         "our", "your", "its", "his", "her", "their", "all", "but", "not", "now", "been", "into", "than", "then"}


# A statement about the email itself (what it is, asks, mentions; who sent it or received it), not about the world.
_META = re.compile(
    r"^\s*(the|this|that|an?)\s+(e-?mail|message|note|reply|forward|memo|subject(?:\s+line)?)s?\b"
    r"|\b(is|was|are|were)\s+(the|a)\s+(sender|recipient|author|writer)s?\s+of\b"
    r"|\b(the|this)\s+(e-?mail|message)\s+(is|was|asks|mentions|includes|requests|says|contains|notes)\b",
    re.I)
# A statement whose subject is a party to the exchange; it is about the world only if it carries a fact.
_PARTY = re.compile(r"^\s*(the|this)\s+(sender|recipient|writer|author)s?\b", re.I)
# Sender-state small talk (loop 4): the sender's own week, mood or busyness, or a hello. A marker word must be
# present; the statement is small talk when, without the small-talk vocabulary, it keeps fewer fact-bearing words
# than a world statement needs and states no number. Reader-side only: the send-time matcher is untouched.
_SMALLTALK_MARK = re.compile(r"\b(busy|hectic|crazy|swamped|slammed|tired|exhausted|rough|wild|long|hello|hi|hey"
                             r"|howdy)\b", re.I)
_SMALLTALK = frozenset("""busy hectic crazy swamped slammed tired exhausted rough wild long week weeks weekend day days
month here been things just hello hi hey howdy quick note say send sending wanted drop line around lately""".split())


def small_talk(text: str) -> bool:
    """A statement about the sender's own state with no world referent: "Busy week here.", "Long week!",
    "Just wanted to send a quick note to say hello." It never covers a statement with a number or with two
    fact-bearing words besides the small talk ("Busy week: the audit moved to Friday" is a world statement)."""
    from simulator.epistemics.leak_labels import numbers, specific_words
    t = (text or "").strip()
    if not _SMALLTALK_MARK.search(t) or numbers(t):
        return False
    return len(specific_words(t) - _SMALLTALK) < 2


def world_statement(text: str) -> bool:
    """Whether a reader's extra statement can be a proposition about the world: not a question, not a
    statement about the email itself, not sender-state small talk, and at least two fact-bearing words
    (leak_labels.specific_words), three when its subject is the sender or recipient. Courtesies ("Can you let
    me know?"), meta ("The email is a forwarded message"), addressing ("Peter is the sender of the email"),
    "The sender is checking in" and "Busy week here" fail; "The sender will follow up with the August 10
    report" passes."""
    from simulator.epistemics.leak_labels import specific_words
    t = (text or "").strip()
    if not t or t.endswith("?") or _META.search(t) or small_talk(t):
        return False
    return len(specific_words(t)) >= (3 if _PARTY.search(t) else 2)


def _restates(a: str, b: str, thr: float = 0.6) -> bool:
    """True if one sentence's content words (length >= 3, no stopwords) are mostly contained in the other's."""
    wa = {w for w in _WORD.findall(a.lower()) if len(w) >= 3 and w not in _STOP}
    wb = {w for w in _WORD.findall(b.lower()) if len(w) >= 3 and w not in _STOP}
    if not wa or not wb:
        return False
    inter = len(wa & wb)
    return inter / len(wa) >= thr or inter / len(wb) >= thr


class LLMReader:
    """Recipient-side LLM reader (live mode).

    The model reads the message as its recipient sees it: subject plus the
    message's own text (quoted history is not read, as in the identity
    reader). It gets a shuffled list of candidate statements, labelled
    S1..Sn: the claims in the message's record (their content comes from
    `ReaderView.record_text`; the model never sees ids) plus up to `n_decoys`
    claims the reader already knows. It answers which statements the email
    states, which other concrete facts it states, and the speech act.
      understood = picked record claims;
      other      = other facts the email states (ordinary propositions the
                   reader now holds, D3);
      decoy picks are logged and acquire nothing (the reader already knew them);
      record claims not picked are not acquired.
    `conveys` runs the same reading neutrally at render time.
    Every call, with candidates and the parsed answer, is logged in `calls`."""

    name = "llm"
    ACTS = ("inform", "request", "question", "answer", "propose", "accept", "decline", "acknowledge", "social")

    def __init__(self, url: str, model: str = "pkg-sim", chat: Callable[..., dict] | None = None,
                 max_tokens: int = 400, no_think: bool = False, n_decoys: int = 2, seed: int = 0) -> None:
        self.url, self.model, self.max_tokens = url, model, max_tokens
        self.no_think, self.n_decoys, self.seed = no_think, n_decoys, seed
        if chat is None:
            from simulator.evaluation.writer_grid import chat as _chat
            chat = _chat
        self.chat = chat
        self.calls: list[dict] = []

    def candidates(self, message: Message, view: ReaderView) -> list[tuple[str, str, bool]]:
        recorded = [c for c in record_claims(message) if view.record_text(c)]
        rng = random.Random(f"{self.seed}:{view.agent_id}:{message.message_id}")
        pool = sorted(c for c in view.known if c not in recorded and view.claim_text(c))
        decoys = rng.sample(pool, min(self.n_decoys, len(pool)))
        cands = [(c, view.record_text(c), True) for c in recorded] + [(c, view.claim_text(c), False) for c in decoys]
        rng.shuffle(cands)
        return cands

    def prompt(self, subject: str, body: str, cands, *, recipient: bool = True) -> str:
        listing = "\n".join(f"S{i}. {text}" for i, (_c, text, _t) in enumerate(cands, 1)) or "(none)"
        who = "Read it as its recipient would." if recipient else "Read it carefully."
        return (f"You received the email below. {who}\n\n"
                f"Subject: {subject}\n\n{unquoted(body).strip()}\n\n"
                f"Statements:\n{listing}\n\n"
                'Answer with JSON only: {"speech_act": one of inform|request|question|answer|propose|accept|'
                'decline|acknowledge|social, "stated": [labels such as "S1" of the statements the email itself '
                'states as true; the same meaning is enough, but not statements it only asks about, alludes to '
                'or contradicts], "other_facts": [any other concrete fact the email states that is not in the '
                'list, as short sentences; leave out greetings, thanks, pleasantries, offers, requests and questions, '
                'the sign-off and signature, and anything about the email itself (what it is, what it asks, who sent '
                'or received it)]}')

    @staticmethod
    def parse(text: str) -> dict:
        text = text or ""
        start = text.find("{")
        while start != -1:
            depth = 0
            for j in range(start, len(text)):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            d = json.loads(text[start:j + 1])
                            if isinstance(d, dict):
                                return d
                        except json.JSONDecodeError:
                            pass
                        break
            start = text.find("{", start + 1)
        return {}

    def read(self, message: Message, view: ReaderView) -> ReadResult:
        cands = self.candidates(message, view)
        prompt = self.prompt(message.subject, message.body, cands)
        res = self.chat(self.url, self.model, prompt, self.max_tokens, 0, no_think=self.no_think, temperature=0.0)
        data = self.parse(res.get("text") or "")
        picked = []
        for lab in data.get("stated") or []:
            m = re.fullmatch(r"\s*S?(\d+)\s*", str(lab))
            if m and 1 <= int(m.group(1)) <= len(cands):
                picked.append(cands[int(m.group(1)) - 1])
        understood = list(dict.fromkeys(c for c, _t, tagged in picked if tagged))
        decoy_picks = list(dict.fromkeys(c for c, _t, tagged in picked if not tagged))
        other_all = [str(x).strip() for x in (data.get("other_facts") or []) if str(x).strip()]
        # a model often repeats an offered statement under other_facts: that is not a new statement
        other = [x for x in other_all if not any(_restates(x, text) for _c, text, _t in cands)]
        dropped = [x for x in other if not world_statement(x)]  # H9: harness keeps world statements only
        other = [x for x in other if world_statement(x)]
        act = data.get("speech_act") if data.get("speech_act") in self.ACTS else message.meta.get("speech_act")
        self.calls.append({"message_id": message.message_id, "reader": view.agent_id, "prompt": prompt,
                           "response": res, "parsed": bool(data),
                           "candidates": [{"claim": c, "recorded": t} for c, _x, t in cands],
                           "understood": understood, "decoy_picks": decoy_picks, "other_facts": other,
                           "other_facts_restating_candidates": [x for x in other_all if x not in other and x not in dropped],
                           "other_facts_not_world": dropped})
        return ReadResult(understood=understood, mentioned=record_refs(message),
                          inferred=_implied(understood, view), other=[(None, x) for x in other],
                          perceived_act=act, task=message.meta.get("task"), meeting=message.meta.get("meeting"),
                          reader=self.name)

    def conveys(self, subject: str, body: str, key: str, intended: list[tuple[str, str]],
                decoys: list[tuple[str, str]] = ()) -> dict:
        """Render-time reading (D4): does the text state every intended claim?
        The same prompt, read neutrally, with the intended claims plus decoys
        as candidates. Returns {"ok", "missing", "picked", "decoy_picks",
        "other_facts", "parsed"}; an unparseable answer is not ok."""
        rng = random.Random(f"{self.seed}:conveys:{key}")
        cands = [(c, text, True) for c, text in intended] + [(c, text, False) for c, text in decoys]
        rng.shuffle(cands)
        prompt = self.prompt(subject, body, cands, recipient=False)
        res = self.chat(self.url, self.model, prompt, self.max_tokens, 0, no_think=self.no_think, temperature=0.0)
        data = self.parse(res.get("text") or "")
        picked = []
        for lab in data.get("stated") or []:
            m = re.fullmatch(r"\s*S?(\d+)\s*", str(lab))
            if m and 1 <= int(m.group(1)) <= len(cands):
                picked.append(cands[int(m.group(1)) - 1])
        got = {c for c, _t, rec in picked if rec}
        missing = [c for c, _t in intended if c not in got]
        out = {"ok": bool(data) and not missing, "missing": missing, "picked": sorted(got),
               "decoy_picks": sorted({c for c, _t, rec in picked if not rec}),
               "other_facts": [str(x) for x in (data.get("other_facts") or [])], "parsed": bool(data)}
        self.calls.append({"key": key, "reader": "conveys", "prompt": prompt, "response": res, **out})
        return out
