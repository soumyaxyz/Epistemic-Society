"""Well-formedness gate: is a rendered email written in language at all?

The surface audit checks what an email asserts and the send-time check what it
restates; neither looks at whether the text is language. A writer that emits
token soup ("IntermediateSimulator 'DisconnectedRoutes resolveAuthenticator ...")
asserts no claim and restates none, so both pass it. This gate runs on the
sender's own text (quotes and claim tags removed) before commit; a failure is a
failed attempt like any other (regenerate, then the certified template).

The criteria are properties of written language, not fitted to any corpus.
Each threshold is set so that ordinary prose, including terse business mail,
clears it by a wide margin; the real corpora are used only to report the
trigger rate (a sanity floor), never to choose a value.

  word_shape   share of tokens shaped like words of the text's language:
               lowercase or capitalized alphabetic words (with apostrophes and
               hyphens), short all-caps acronyms, numbers, dates, times, amounts,
               e-mail addresses, URLs, and tokens of the world's own names and
               claims. CamelCase inside a token (resolveAuthenticator) is not a
               word shape. Prose is mostly words, so a text whose tokens are less
               than half word-shaped is not prose: fail below MIN_WORD_SHAPE
               (applied from MIN_TOKENS tokens, so a two-word reply is not judged
               on a ratio).
  script       letters outside the world's script (Latin) that are not part of
               the world's names: fail at MAX_FOREIGN_LETTERS or more.
  long_run     a run of letters that cannot be a word: the longest alphabetic
               run inside any token, after splitting on everything that is not a
               letter (punctuation, '@', '.', '_', '/', '=', '-', digits) and at
               camelCase boundaries. Dictionary words stay under 30 letters, so a
               run of MAX_RUN or more letters is not a word. Separators, paths,
               mail headers, URLs and dotted one-liners split into short runs and
               never count.
  loop         degenerate repetition. A decoding loop repeats long stretches; a
               list repeats short headers. So: one token repeated MAX_REPEAT or
               more times in a row (never prose), or, over the lines that are not
               list items (a line starting with a bullet, a number or a bracketed
               index), a text that is largely a copy of itself: from
               LOOP_MIN_TRIGRAMS word 3-grams on, LOOP_SHARE or more of them repeat
               an earlier 3-gram (1 - distinct / total). Prose rarely repeats a
               3-gram at all; a body written twice repeats just under half of its
               3-grams (the two seams are new), so LOOP_SHARE sits below 1/2.
  slot         an unfilled template slot: a bracketed span that names a kind of
               value instead of giving one ([Name], [Your Name], [NUMBER],
               [Phone Number], [Contact Information]) or marks a removal
               ([REDACTED], [REMOVED]). A sent email fills its slots, so one such
               span fails. Writers trained on redacted mail, or prompted with a
               letter template, emit them.
  bpe          an undecoded byte-level BPE symbol: U+0120 (the space marker) or
               U+010A (the newline marker) in the sender's text. A serving
               harness that detokenizes with the wrong tokenizer leaves them
               ("Got<U+0120>it.") and often drops the spaces they stood for
               ("Areyoufree"), so substitution cannot restore the text; one
               symbol fails and the draft is regenerated. Neither letter occurs
               in the worlds' languages.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable

MIN_TOKENS = 8
MIN_WORD_SHAPE = 0.5
MAX_FOREIGN_LETTERS = 3
MAX_RUN = 40
MAX_REPEAT = 6
LOOP_MIN_TRIGRAMS = 30
LOOP_SHARE = 0.4
BPE_MARKERS = ("Ġ", "Ċ")  # byte-level BPE space and newline symbols (criterion bpe)

_WORD = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ]?[a-zß-öø-ÿ]+(?:['’][a-z]{1,3})?$")  # word, Word, don't, Peter's
_ACRONYM = re.compile(r"^[A-Z]{1,6}s?$|^[A-Z]{1,5}\d{0,3}$")  # CEO, FERC, Q3, IDs, PDFs
_HYPHENATED = re.compile(r"^[A-Za-zÀ-ÿ]+(?:-[A-Za-zÀ-ÿ]+)+$")  # follow-up, Jean-Pierre
_NUMERIC = re.compile(r"^[#$€£(]?[+-]?\d[\d,.:/\-]*(?:%|[ap]\.?m\.?|st|nd|rd|th|k|m|bn|s)?[)]?$", re.I)
_URL = re.compile(r"^(?:https?://|www\.)\S+$|^[\w.+-]+@[\w-]+\.[\w.-]+$", re.I)
_PUNCT = "\"'“”‘’()[]{}<>,.;:!?*_…–—-/\\|"
_CAMEL = re.compile(r"(?<=[a-zß-öø-ÿ])(?=[A-ZÀ-ÖØ-Þ])")
_SLOT_NOUNS = ("name", "names", "number", "email", "e-mail", "phone", "date", "time", "title", "address", "company",
               "organization", "org", "information", "info", "url", "link", "signature", "position", "location",
               "department", "extension", "amount", "recipient", "sender")
_SLOT = re.compile(r"\[\s*(?:[A-Za-z'’-]+\s+){0,3}(?:" + "|".join(re.escape(w) for w in _SLOT_NOUNS)
                   + r")\s*\]|\[\s*(?:REDACTED|REMOVED)\s*\]", re.I)
_LIST_ITEM = re.compile(r"^\s*(?:[-*•·o>]\s|\d{1,3}[.):]\s*|\(?[0-9a-zA-Z]{1,3}\)\s*|\[\w{1,3}\]\s*|[a-zA-Z][.)]\s)")


def _core(tok: str) -> str:
    return tok.strip(_PUNCT)


def name_tokens(texts: Iterable[str]) -> frozenset[str]:
    """Tokens of the world's names and claim texts, which pass word_shape and script checks as written."""
    out = set()
    for t in texts:
        for tok in (t or "").split():
            c = _core(tok)
            if c:
                out.add(c)
                out.update(p for p in re.split(r"[-'’]", c) if p)
    return frozenset(out)


def word_shaped(tok: str, names: frozenset[str] = frozenset()) -> bool:
    c = _core(tok)
    if not c:
        return True  # bare punctuation (a dash, an ellipsis) is not evidence either way
    if c in names or _URL.match(c) or _NUMERIC.match(c):
        return True
    return bool(_WORD.match(c) or _ACRONYM.match(c) or (_HYPHENATED.match(c) and all(
        _WORD.match(p) or _ACRONYM.match(p) for p in c.split("-"))))


def _letter_runs(tok: str):
    run = []
    for ch in tok + " ":
        if ch.isalpha():
            run.append(ch)
        elif run:
            yield from _CAMEL.split("".join(run))
            run = []


def longest_letter_run(text: str) -> int:
    return max((len(r) for tok in (text or "").split() for r in _letter_runs(tok)), default=0)


def _prose_tokens(text: str) -> list[str]:
    """Lower-cased tokens of the lines that are not list items."""
    return [t.lower() for line in (text or "").splitlines() if not _LIST_ITEM.match(line) for t in line.split()]


def _foreign_letters(text: str, names: frozenset[str]) -> int:
    n = 0
    for tok in text.split():
        if _core(tok) in names:
            continue
        for ch in tok:
            if ch.isalpha() and not unicodedata.name(ch, "").startswith("LATIN"):
                n += 1
    return n


def has_slot(text: str) -> bool:
    """True when `text` holds an unfilled template slot (criterion `slot`)."""
    return bool(_SLOT.search(text or ""))


def check(text: str, names: frozenset[str] = frozenset()) -> dict:
    """{"ok", "reasons", and the measured values}. `text`: the sender's own text."""
    toks = (text or "").split()
    n = len(toks)
    shaped = sum(1 for t in toks if word_shaped(t, names))
    share = shaped / n if n else 1.0
    foreign = _foreign_letters(text or "", names)
    longest = longest_letter_run(text)
    low = [t.lower() for t in toks]
    rep, best = 1, 1
    for a, b in zip(low, low[1:]):
        rep = rep + 1 if a == b else 1
        best = max(best, rep)
    prose = _prose_tokens(text)
    grams = Counter(zip(prose, prose[1:], prose[2:]))
    total = sum(grams.values())
    loop_share = 1 - len(grams) / total if total else 0.0
    slots = _SLOT.findall(text or "")
    bpe = sum((text or "").count(ch) for ch in BPE_MARKERS)
    reasons = []
    if slots:
        reasons.append("slot")
    if bpe:
        reasons.append("bpe")
    if n >= MIN_TOKENS and share < MIN_WORD_SHAPE:
        reasons.append("word_shape")
    if foreign >= MAX_FOREIGN_LETTERS:
        reasons.append("script")
    if longest >= MAX_RUN:
        reasons.append("long_run")
    if best >= MAX_REPEAT or (total >= LOOP_MIN_TRIGRAMS and loop_share >= LOOP_SHARE):
        reasons.append("loop")
    return {"ok": not reasons, "reasons": reasons, "tokens": n, "word_shape": round(share, 4),
            "foreign_letters": foreign, "longest_run": longest, "max_repeat": best,
            "repeated_trigram_share": round(loop_share, 4), "slots": slots[:5], "bpe_markers": bpe}
