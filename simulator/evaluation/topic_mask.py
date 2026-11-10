"""Topic-neutral text: mask what an email is about, keep how it is written.

The plain text auditor (TF-IDF word 1-2 + char 2-5) separates generated from
real mail on substance as well as style: scenario names, products and facts
differ from Enron's by construction. The topic-neutral auditor reads only the
writing. `mask` rewrites a text so that

  removed     every open-class (content) word, named entities (people,
              organizations, places, products), numbers, money, percentages,
              dates, times, weekdays and months, URLs, email addresses, phone
              numbers, and slot placeholders already in the text (<DATE>,
              [Name], ...);
  kept        closed-class function words (articles, pronouns, prepositions,
              conjunctions, auxiliaries and modals, negation, quantifiers,
              wh-words, common adverbs and particles), email discourse markers
              (greetings, thanks, please, sign-offs, yes/no/ok), punctuation,
              line breaks, blank lines, quoting marks, indentation, and the
              shape of every masked word.

Masked words become shape tokens: <W> for a content word, with its case
pattern (W lower, Wc Capitalized, WU ALL CAPS) and a length bucket (s <= 4,
m 5-7, l >= 8 characters), so word length, capitalization habits and
sentence and message length survive while vocabulary does not. A capitalized
word that does not start a sentence is a proper-noun proxy and becomes
<NAME>; entities and numbers become <NAME>, <NUM>, <MONEY>, <PCT>, <DATE>,
<TIME>, <URL>, <EMAIL>, <PHONE>.

Content words are masked wholesale (closed-class whitelist), a superset of any
vocabulary that discriminates topic between corpora, so no topic list has to
be learned from either side. No tagger or NER model is needed: entities fall
out of the capitalization rule and the numeric patterns.
"""

from __future__ import annotations

import re
from functools import lru_cache

FUNCTION_WORDS = frozenset("""
a an the this that these those such what which who whom whose whoever whatever whichever
i me my mine myself we us our ours ourselves you your yours yourself yourselves he him his himself
she her hers herself it its itself they them their theirs themselves one ones oneself someone somebody
something anyone anybody anything everyone everybody everything noone nobody nothing none
all any both each either every few many much more most neither no nor other another others several some
enough less least own same
about above across after against along amid among around as at before behind below beneath beside besides
between beyond but by despite down during except for from in inside into like near of off on onto out
outside over past per since than through throughout till to toward towards under underneath unlike until
up upon via with within without
and or so yet if unless because although though while whereas whether once lest
be am is are was were been being have has had having do does did doing done
will would shall should can could may might must ought need dare
not n't never also just only even still already again ever yet very too quite rather really almost
here there where when why how then now today tomorrow yesterday tonight soon later always often sometimes
usually perhaps maybe probably else instead however therefore thus otherwise meanwhile anyway indeed
let lets get got gets getting go going goes went gone make made makes making take took takes taking
give gave given gives come came comes coming see saw seen look looks know knew known think thought
say said says tell told want wanted wants keep kept put puts set
i'm i've i'll i'd you're you've you'll you'd we're we've we'll we'd they're they've they'll they'd
he's she's it's that's there's here's what's who's let's isn't aren't wasn't weren't don't doesn't
didn't won't wouldn't can't cannot couldn't shouldn't haven't hasn't hadn't mustn't
""".split())
DISCOURSE = frozenset("""
hi hello hey dear thanks thank thx please pls regards sincerely best cheers sorry yes yeah yep no ok okay
fyi asap re fw fwd cc bcc attached attachment attachments original message forwarded sent subject
morning afternoon evening glad hope great good sure note
""".split())
KEEP = FUNCTION_WORDS | DISCOURSE
MONTHS = ("jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|january|february|march|april|june|july|august|"
          "september|october|november|december")
DAYS = "mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun|monday|tuesday|wednesday|thursday|friday|saturday|sunday"

_SUBS = [
    (re.compile(r"<\s*(?:mailto:)?[^<>\s]+@[^<>\s]+>|\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), " <EMAIL> "),
    (re.compile(r"\b(?:https?://|ftp://|www\.)\S+", re.I), " <URL> "),
    # placeholders already present (deidentified references, LLM templates)
    (re.compile(r"<\s*(DATE|TIME)[^<>]*>"), r" <\1> "),
    (re.compile(r"<\s*(?:NUMBER|NUM|AMOUNT|MONEY|PERCENT|PHONE)[^<>]*>"), " <NUM> "),
    (re.compile(r"<\s*(EMAIL|URL)[^<>]*>"), r" <\1> "),
    (re.compile(r"<\s*(?!(?:DATE|TIME|NUM|EMAIL|URL|NAME|MONEY|PCT|PHONE)>)[A-Z_]{2,}[^<>]*>"), " <NAME> "),
    (re.compile(r"\[\s*[A-Z][^\]\n]{0,40}\]"), " <NAME> "),
    (re.compile(r"\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"), " <PHONE> "),
    (re.compile(r"\b\d{1,4}[/-]\d{1,2}(?:[/-]\d{2,4})?\b"), " <DATE> "),
    (re.compile(rf"\b(?:{MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b", re.I), " <DATE> "),
    # bare month and weekday names, capitalized (the modal "may" stays a function word)
    (re.compile(r"\b(?:" + "|".join(x.capitalize() for x in f"{MONTHS}|{DAYS}".split("|") if x != "may")
                + r")\b\.?"), " <DATE> "),
    (re.compile(r"\b\d{1,2}(?::\d{2})+\s*(?:[ap]\.?m\.?)?|\b\d{1,2}\s*[ap]\.?m\.?\b", re.I), " <TIME> "),
    (re.compile(r"[$£€]\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:k|m|mm|bn|million|billion))?\b", re.I), " <MONEY> "),
    (re.compile(r"\b\d[\d,]*(?:\.\d+)?\s?%"), " <PCT> "),
    (re.compile(r"\b\d[\d,]*(?:\.\d+)?(?:st|nd|rd|th|s|k|m)?\b", re.I), " <NUM> "),
]
_TOKEN = re.compile(r"<[A-Z]+>|[A-Za-z]+(?:'[A-Za-z]+)?|\n|[ \t]+|[^\sA-Za-z]")
_SENT_END = re.compile(r"[.!?:;]$|^\n$")


def _shape(w: str) -> str:
    case = "WU" if w.isupper() and len(w) > 1 else ("Wc" if w[:1].isupper() else "W")
    n = len(w)
    return f"<{case}{'s' if n <= 4 else 'm' if n <= 7 else 'l'}>"


def mask(text: str) -> str:
    """Topic-neutral rewrite of `text` (see module docstring)."""
    t = text or ""
    for pat, rep in _SUBS:
        t = pat.sub(rep, t)
    out, start = [], True  # start of a sentence or line
    for tok in _TOKEN.findall(t):
        if tok.startswith("<") and tok.endswith(">"):
            out.append(tok)
            start = False
        elif tok[0].isalpha():
            low = tok.lower()
            if low in KEEP:
                out.append(tok)
            elif tok[0].isupper() and not start and not tok.isupper():
                out.append("<NAME>")  # mid-sentence capital: proper-noun proxy
            else:
                out.append(_shape(tok))
            start = False
        else:
            out.append(tok)
            if tok == "\n" or tok in ".!?:;":
                start = True
            elif not tok.isspace():
                start = start and tok in "\"'([>-*"
    s = "".join(out)
    return re.sub(r"[ \t]+", " ", re.sub(r" *\n *", "\n", s)).strip()


_ANALYZE = re.compile(r"<[A-Za-z]+>|[A-Za-z]+(?:'[A-Za-z]+)?|\n|[^\sA-Za-z]")


def masked_tokens(masked: str) -> list[str]:
    """Tokens of a masked text: shape/entity tokens, kept words (lowercased),
    punctuation and line breaks (as <NL>)."""
    return ["<NL>" if x == "\n" else (x if x.startswith("<") else x.lower()) for x in _ANALYZE.findall(masked)]


def masked_ngrams(masked: str, n_max: int = 3) -> list[str]:
    """1..n_max-grams of `masked_tokens` (the analyzer of the masked-token TF-IDF)."""
    toks = masked_tokens(masked)
    return [" ".join(toks[i:i + n]) for n in range(1, n_max + 1) for i in range(len(toks) - n + 1)]


def layout_features(text: str) -> list[float]:
    """Length, layout and register features of the unmasked text, none of them lexical."""
    import math
    lines = (text or "").splitlines() or [""]
    words = (text or "").split()
    n = max(len(words), 1)
    letters = [c for c in text or "" if c.isalpha()]
    return [math.log1p(len(words)), math.log1p(len(lines)), sum(1 for x in lines if not x.strip()) / len(lines),
            sum(len(x) for x in lines) / len(lines), sum(1 for x in lines if x.startswith(">")) / len(lines),
            sum(1 for c in letters if c.isupper()) / max(len(letters), 1),
            sum(1 for c in text or "" if c in ",;:") / n, sum(1 for c in text or "" if c in "!?") / n,
            sum(1 for c in text or "" if c == ".") / n, sum(len(w) for w in words) / n]


LAYOUT_FEATURES = ["log_words", "log_lines", "blank_line_share", "mean_line_chars", "quoted_line_share",
                   "upper_letter_share", "comma_semicolon_per_word", "exclaim_question_per_word",
                   "period_per_word", "mean_word_chars"]


def masked_text_model(seed: int = 0):
    """The topic-neutral auditor: logistic regression on TF-IDF of masked
    token 1-3-grams, masked character 2-5-grams, and the layout features."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FunctionTransformer, make_pipeline, make_union
    from sklearn.preprocessing import StandardScaler

    text_part = make_pipeline(FunctionTransformer(mask_all), make_union(
        TfidfVectorizer(analyzer=masked_ngrams, min_df=2, max_features=50000, sublinear_tf=True),
        TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=50000, sublinear_tf=True)))
    lay = make_pipeline(FunctionTransformer(layout_matrix), StandardScaler())
    return make_pipeline(make_union(text_part, lay), LogisticRegression(max_iter=3000, C=1.0, random_state=seed))


@lru_cache(maxsize=200_000)
def _mask_cached(text: str) -> str:
    return mask(text)


def mask_all(xs) -> list[str]:
    return [_mask_cached(x) for x in xs]


def layout_matrix(xs):
    import numpy as np
    return np.array([layout_features(x) for x in xs]).reshape(-1, len(LAYOUT_FEATURES))


def text_model(seed: int = 0):
    """The plain text auditor (writer grid / sealed protocol): TF-IDF word
    1-2 + char 2-5 logistic regression on the raw text."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    return make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000),
                                    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                                    max_features=50000)),
                         LogisticRegression(max_iter=2000, C=1.0, random_state=seed))
