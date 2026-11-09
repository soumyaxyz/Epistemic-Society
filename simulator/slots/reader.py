"""Reader slot: what does THIS recipient take from an email it reads?

docs/architecture.md Part 0: each recipient, at its own check-in, reads the
rendered text with a reader model and independently infers what it says. The
reader sees only the message (and its quoted thread) and the recipient's own
H_i(t), B_i(t), C_i(t), never the world state or the sender's intended
claims. The result:
 - understood claims, acquired as testimony from the sender via the message;
 - inferred claims (implicature), acquired in derivation mode;
 - misreadings: statements matching no claim the reader can map, which the
   engine registers as new false claims originating in this reading event.

 - `IdentityReader` (rule/test mode): understood = the asserted tags in the
   message's own text, mentioned = the mention tags; inferred = the author-
   supplied implicature table applied to what was understood. Speech act and
   task come from the message's structured meta (understood = intended).
 - `NoisyReader`: wraps a reader and misreads each understood claim with a
   seeded probability, so the misread path is testable without an LLM.
 - `LLMReader`: adapter stub for a recipient-conditioned LLM reader.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Callable, Protocol

from simulator.channels.email import Message, unquoted
from simulator.slots.extractor import ASSERT_MARK, MENTION_MARK


@dataclass
class ReaderView:
    agent_id: str
    known: set[str]  # H_i(t) claim ids
    believed: set[str]  # B_i(t)
    commitments: list  # C_i(t)
    claim_text: Callable[[str], str | None]  # content of claims the reader knows (None otherwise)
    implicatures: dict[str, list[str]] = field(default_factory=dict)  # author-supplied "A implies B"


@dataclass
class ReadResult:
    understood: list[str] = field(default_factory=list)
    mentioned: list[str] = field(default_factory=list)
    inferred: list[str] = field(default_factory=list)
    # (claim the reader believes it is reading about, or None; the content it took away)
    misread: list[tuple[str | None, str]] = field(default_factory=list)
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
        own = unquoted(message.body)
        understood = list(dict.fromkeys(ASSERT_MARK.findall(own)))
        mentioned = [c for c in dict.fromkeys(MENTION_MARK.findall(own)) if c not in understood]
        return ReadResult(understood=understood, mentioned=mentioned, inferred=_implied(understood, view),
                          perceived_act=message.meta.get("speech_act"), task=message.meta.get("task"),
                          meeting=message.meta.get("meeting"), reader=self.name)


class NoisyReader:
    """Misreads each understood claim with probability `p_misread`, seeded
    by (seed, reader, message): the reader takes away a distorted version
    of the message's own sentence for that claim (a shifted number or a
    negation, `distort_text`) instead, which the engine registers as a new
    false claim with that content."""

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
                sentence = claim_sentence(message.body, c)
                res.misread.append((c, distort_text(sentence, rng) if sentence else "(as understood) " + _distort(c, rng)))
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


class LLMReader:
    """Recipient-conditioned LLM reader adapter (stub; no live calls in
    tests). The prompt holds the message text and the reader's own known
    claims only. The model answers which known claims the email asserts,
    which new statements it makes (mapped to misreadings when they match no
    known claim), and what it implies."""

    name = "llm"

    def __init__(self, url: str, model: str = "pkg-sim", chat: Callable[..., dict] | None = None,
                 max_tokens: int = 400) -> None:
        self.url, self.model, self.max_tokens = url, model, max_tokens
        if chat is None:
            from simulator.evaluation.writer_grid import chat as _chat
            chat = _chat
        self.chat = chat
        self.calls: list[dict] = []

    def prompt(self, message: Message, view: ReaderView) -> str:
        known = "\n".join(f"- {c}: {view.claim_text(c)}" for c in sorted(view.known) if view.claim_text(c))
        return ("You are reading an email you received. Using only the email and what you already know, say "
                "what it tells you.\nWhat you already know:\n" + (known or "(nothing relevant)") +
                f"\n\nSubject: {message.subject}\n\n{unquoted(message.body)}\n\n"
                'Answer with JSON only: {"speech_act": one of inform|request|question|answer|propose|accept|'
                'decline|acknowledge|social, "tagged": [tags like F1 that the email asserts], '
                '"new_statements": [facts it states that you cannot match to a tag], "implies": [tags it implies]}')

    def read(self, message: Message, view: ReaderView) -> ReadResult:
        prompt = self.prompt(message, view)
        res = self.chat(self.url, self.model, prompt, self.max_tokens, 0)
        self.calls.append({"message_id": message.message_id, "reader": view.agent_id, "prompt": prompt,
                           "response": res})
        try:
            data = json.loads(res.get("text") or "{}")
        except json.JSONDecodeError:
            data = {}
        own = unquoted(message.body)
        tags_in_text = set(ASSERT_MARK.findall(own))
        understood = [c for c in data.get("tagged", []) if c in tags_in_text]
        misread = [(None, str(s)) for s in data.get("new_statements", [])]
        inferred = [c for c in data.get("implies", []) if c in view.known or c in tags_in_text]
        return ReadResult(understood=understood, mentioned=list(MENTION_MARK.findall(own)), inferred=inferred,
                          misread=misread, perceived_act=data.get("speech_act") or message.meta.get("speech_act"),
                          task=message.meta.get("task"), meeting=message.meta.get("meeting"), reader=self.name)
