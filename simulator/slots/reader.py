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
    # content of a claim whose tag the message carries (LLM reader's matching instrument; never shown as ids)
    tag_text: Callable[[str], str | None] = lambda c: None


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


_WORD = re.compile(r"[a-z0-9$%]+")
_STOP = {"the", "and", "for", "from", "with", "this", "that", "was", "were", "are", "has", "have", "had", "will",
         "our", "your", "its", "his", "her", "their", "all", "but", "not", "now", "been", "into", "than", "then"}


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
    message's own text with claim tags stripped (quoted history is not read,
    as in the identity reader). It gets a shuffled list of candidate
    statements, labelled S1..Sn: the claims whose tags the text carries
    (their content comes from `ReaderView.tag_text`, the matching instrument;
    the model never sees ids or tags) plus up to `n_decoys` claims the reader
    already knows. It answers which statements the email states, which other
    concrete facts it states, and the speech act.
      understood = picked candidates that the text tags (only tagged claims
                   can be acquired: the closed-world guarantee holds);
      misread    = other facts (new false claims originating in this reading);
      decoy picks are logged and acquire nothing (the reader already knew them);
      tagged claims not picked are missed (not acquired).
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
        own = unquoted(message.body)
        tagged = [c for c in dict.fromkeys(ASSERT_MARK.findall(own)) if view.tag_text(c)]
        rng = random.Random(f"{self.seed}:{view.agent_id}:{message.message_id}")
        pool = sorted(c for c in view.known if c not in tagged and view.claim_text(c))
        decoys = rng.sample(pool, min(self.n_decoys, len(pool)))
        cands = [(c, view.tag_text(c), True) for c in tagged] + [(c, view.claim_text(c), False) for c in decoys]
        rng.shuffle(cands)
        return cands

    def prompt(self, message: Message, view: ReaderView, cands) -> str:
        from simulator.slots.extractor import strip_markers
        listing = "\n".join(f"S{i}. {text}" for i, (_c, text, _t) in enumerate(cands, 1)) or "(none)"
        return ("You received the email below. Read it as its recipient would.\n\n"
                f"Subject: {message.subject}\n\n{strip_markers(unquoted(message.body)).strip()}\n\n"
                f"Statements:\n{listing}\n\n"
                'Answer with JSON only: {"speech_act": one of inform|request|question|answer|propose|accept|'
                'decline|acknowledge|social, "stated": [labels such as "S1" of the statements the email itself '
                'states as true; the same meaning is enough, but not statements it only asks about, alludes to '
                'or contradicts], "other_facts": [any other concrete fact the email states that is not in the '
                'list, as short sentences; leave out greetings, thanks, pleasantries, requests and questions]}')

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
        prompt = self.prompt(message, view, cands)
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
        act = data.get("speech_act") if data.get("speech_act") in self.ACTS else message.meta.get("speech_act")
        own = unquoted(message.body)
        self.calls.append({"message_id": message.message_id, "reader": view.agent_id, "prompt": prompt,
                           "response": res, "parsed": bool(data),
                           "candidates": [{"claim": c, "tagged": t} for c, _x, t in cands],
                           "understood": understood, "decoy_picks": decoy_picks, "other_facts": other,
                           "other_facts_restating_candidates": [x for x in other_all if x not in other]})
        return ReadResult(understood=understood, mentioned=list(dict.fromkeys(MENTION_MARK.findall(own))),
                          inferred=_implied(understood, view), misread=[(None, x) for x in other],
                          perceived_act=act, task=message.meta.get("task"), meeting=message.meta.get("meeting"),
                          reader=self.name)
