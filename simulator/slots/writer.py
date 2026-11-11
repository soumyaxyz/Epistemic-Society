"""Writer slot: render an authorized email act as subject + body.

Execution contract (docs/architecture.md Part 1, "Certified vs. natural
rendering"): proposal -> Auth_Lambda -> render -> surface audit -> commit or
regenerate. The writer receives only the authorized act (speech act, the
content of the claims it may assert, refs it may mention, thread context and
style), never the sender's whole H_i(t) or the world. Closed-world rule: it may
state only authorized claims.

Email text is real: it never carries claim tags (D1, docs/architecture.md
section 11). The harness keeps the record of what each message conveys.

 - `TemplateWriter`: deterministic, certified. Each asserted claim is
   rendered from its content, each mention as the object of a question.
   Variation (greeting, phrasing, sign-off) is seeded by the act id and
   shaped by the sender's style archetype.
 - `LLMWriter`: natural-mode adapter for an OpenAI-compatible endpoint,
   reusing the writer-grid prompt pieces and `normalize_output`. Disabled in
   tests (no live calls); the engine falls back to the template writer when
   its output fails the gate.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Protocol

from simulator.channels.email import Message, quote

# Style archetypes: aggregate greeting/sign-off rates and verbosity only
# (docs/persona_catalog.md, calibration/personas/*.json card statistics; no
# message text). Unknown ids fall back to "neutral". Author prior.
STYLE_ARCHETYPES: dict[str, dict] = {
    "neutral": {"greeting": 0.5, "signoff": 0.6, "verbosity": 0.5},
    "enron_high-reply_rate_0": {"greeting": 0.035, "signoff": 0.35, "verbosity": 0.4},
    "enron_low-signoff_rate_1": {"greeting": 0.023, "signoff": 0.09, "verbosity": 0.9},
    "enron_high-greeting_rate_2": {"greeting": 0.717, "signoff": 0.466, "verbosity": 0.5},
    "enron_high-avg_recipients_3": {"greeting": 0.024, "signoff": 0.267, "verbosity": 0.4},
    "apache_maintainer": {"greeting": 0.093, "signoff": 0.165, "verbosity": 0.8},
    "apache_core-contributor": {"greeting": 0.294, "signoff": 0.297, "verbosity": 0.7},
    "apache_occasional-contributor": {"greeting": 0.39, "signoff": 0.34, "verbosity": 0.6},
    "apache_newcomer": {"greeting": 0.493, "signoff": 0.367, "verbosity": 0.5},
    "terse": {"greeting": 0.1, "signoff": 0.2, "verbosity": 0.2},
    "warm": {"greeting": 0.9, "signoff": 0.8, "verbosity": 0.6},
    "formal": {"greeting": 0.95, "signoff": 0.95, "verbosity": 0.7},
    "automated": {"greeting": 0.0, "signoff": 0.0, "verbosity": 0.5},
}


@dataclass
class RenderContext:
    act: object  # SemanticAct
    sender_name: str
    recipient_names: list[str]
    claim_text: dict[str, str]  # authorized claims and refs only
    style: str = "neutral"
    parent: Message | None = None
    forwarded: Message | None = None
    when: Callable[[float], str] = lambda t: f"t={t:.0f}"
    topic_title: Callable[[str], str] = lambda t: t.replace("_", " ")
    attempt: int = 0
    org_signature: str = ""
    quoted_sender_name: str = ""
    avoid: tuple[str, ...] = ()  # points a failed send-time check flagged: the writer must not state them


@dataclass
class Rendered:
    subject: str
    body: str
    writer: str
    meta: dict = field(default_factory=dict)


class Writer(Protocol):
    name: str

    def render(self, ctx: RenderContext) -> Rendered: ...


def _first(name: str) -> str:
    return name.split()[0] if name else ""


def _strip_prefix(subject: str) -> str:
    s = subject
    while s[:4].lower() in ("re: ", "fw: ") or s[:5].lower() == "fwd: ":
        s = s[4:] if s[:4].lower() in ("re: ", "fw: ") else s[5:]
    return s


class TemplateWriter:
    name = "template"

    OPENERS = {
        "inform": ["FYI:", "Quick update:", "Heads up:", "For your awareness:", "Passing this along:"],
        "answer": ["Here's what I have:", "To answer your question:", "On your question:", "Sure,"],
        "social": ["Hope you're doing well.", "How's your week going?", "Hope all is good on your end.",
                   "Long week!", "Good to hear from you."],
        "acknowledge": ["Thanks, got it.", "Received, thank you.", "Got it, thanks.", "Thanks for the note.",
                        "Noted."],
        "accept": ["Works for me.", "Sounds good.", "Will do.", "Happy to.", "Yes, that works."],
        "decline": ["Sorry, I can't make that work.", "Unfortunately that doesn't work for me.",
                    "I'll have to pass on this one.", "Sorry, not possible on my end."],
    }
    SOCIAL_LINES = ["Let's grab lunch sometime soon.", "Say hi to everyone for me.",
                    "Talk soon.", "Hope the weekend treats you well.", "We should catch up properly."]

    def render(self, ctx: RenderContext) -> Rendered:
        act = ctx.act
        rng = random.Random(f"{act.act_id}:{ctx.attempt}")
        style = STYLE_ARCHETYPES.get(ctx.style, STYLE_ARCHETYPES["neutral"])
        topic = ctx.topic_title(act.topics[0]) if act.topics else "this"
        sa = act.speech_act
        lines: list[str] = []
        first_names = [_first(n) for n in ctx.recipient_names] or ["all"]
        if sa != "acknowledge" and rng.random() < style["greeting"]:
            lines.append(f"Hi {first_names[0] if len(first_names) == 1 else 'all'},")
            lines.append("")

        def claim_sentences(ids) -> list[str]:
            return [ctx.claim_text.get(c, c) for c in ids]

        def ref_sentences(ids) -> list[str]:
            return [ctx.claim_text.get(c, c) for c in ids]

        if act.forward_of is not None:
            lines.append(rng.choice(["Forwarding this, thought you should see it.", "See below.",
                                     "Sharing in case useful.", "FYI, see below."]))
            lines.extend(claim_sentences(act.claims))
        elif sa == "inform":
            lines.append(rng.choice(self.OPENERS["inform"]))
            lines.extend(claim_sentences(act.claims))
        elif sa == "request":
            task = act.task or {}
            noun = task.get("noun") or f"an update on {topic}"
            due = task.get("due")
            ask = rng.choice(["Could you send me", "Can you put together", "Would you be able to get me",
                              "Please send over"])
            end = "." if ask.startswith("Please") else "?"
            lines.append(f"{ask} {noun}" + (f" by {ctx.when(due)}{end}" if due is not None else end))
            lines.extend(claim_sentences(act.claims))
            lines.extend(f"Re: {s}" for s in ref_sentences(act.refs))
        elif sa == "question":
            if act.refs:
                lines.append(rng.choice(["Is this right?", "Can you confirm this?", "Have you heard this?"]))
                lines.extend(ref_sentences(act.refs))
            else:
                lines.append(rng.choice([f"Any news on {topic}?", f"Do you know anything more about {topic}?",
                                         f"What's the latest on {topic}?", f"Have you heard anything on {topic}?"]))
            lines.extend(claim_sentences(act.claims))
        elif sa == "answer":
            if act.claims:
                lines.append(rng.choice(self.OPENERS["answer"]))
                lines.extend(claim_sentences(act.claims))
            else:
                lines.append(rng.choice([f"Sorry, nothing on {topic} from my side yet.",
                                         f"I haven't heard anything about {topic}.",
                                         "Don't know, sorry. Will let you know if I hear."]))
        elif sa == "propose":
            m = act.meeting or {}
            when = ctx.when(m["start"]) if m.get("start") is not None else "this week"
            lines.append(rng.choice([f"Can we meet {when} to go over {topic}?",
                                     f"Let's get together {when} about {topic}.",
                                     f"Proposing a meeting {when} on {topic}."]))
            lines.extend(claim_sentences(act.claims))
        elif sa in ("accept", "decline", "acknowledge"):
            lines.append(rng.choice(self.OPENERS[sa]))
            lines.extend(claim_sentences(act.claims))
        elif sa == "social":
            lines.append(rng.choice(self.OPENERS["social"]))
            lines.extend(claim_sentences(act.claims))
            if style["verbosity"] > 0.3:
                lines.append(rng.choice(self.SOCIAL_LINES))
        else:
            lines.extend(claim_sentences(act.claims))

        if sa != "acknowledge" and rng.random() < style["signoff"]:
            lines.append("")
            lines.append(rng.choice(["Best,", "Thanks,", "Regards,", "Cheers,", "Thank you,"]))
            lines.append(_first(ctx.sender_name))
        elif sa != "acknowledge" and style["signoff"] > 0:
            lines.append(f"-{_first(ctx.sender_name)[:1]}")
        if ctx.org_signature:
            lines.append(ctx.org_signature)

        body = "\n".join(lines).strip() + "\n"
        quoted_src = ctx.forwarded or ctx.parent
        if quoted_src is not None:
            label = "Forwarded message" if ctx.forwarded is not None else f"On {ctx.when(quoted_src.date)}, {ctx.quoted_sender_name} wrote"
            body += f"\n----- {label} -----\n" + quote(quoted_src.body) + "\n"
        return Rendered(subject=self.subject(act, ctx, topic, rng), body=body, writer=self.name)

    # Subject lines are drawn from the email's own content (D6: distributions, not a fixed list): the fact it
    # carries, the item requested and when, the meeting day, a social plan. Casing and prefix vary per email.
    SOCIAL_PLANS = ["lunch", "coffee", "drinks", "dinner", "golf", "the game", "happy hour", "the party", "the trip",
                    "the kids' thing", "the weekend", "the barbecue", "the concert", "tickets", "the wedding",
                    "the move", "softball", "the fundraiser", "carpool", "the reunion"]
    SOCIAL_WHEN = ["today", "tomorrow", "friday", "this weekend", "next week", "saturday", "tonight", "sunday",
                   "on thursday", "after work", ""]
    SOCIAL_SHAPES = ["{plan} {when}?", "{plan} {when}", "re {plan}", "{plan}", "about {plan}", "{plan} - {when}",
                     "{when} {plan}?", "hey", "hi {name}", "checking in", "long time", "pics", "you around?",
                     "question for you", "did you see this", "thanks again", "congrats!", "quick favor"]

    @staticmethod
    def _gist(text: str, rng: random.Random) -> str:
        """A subject-length gist of a sentence: its first clause, cut to 3 to 8 words."""
        clause = text.replace(";", ",").split(",")[0].strip().rstrip(".")
        words = clause.split()
        if words and words[0].lower() in ("the", "a", "an") and rng.random() < 0.6:
            words = words[1:]
        n = min(len(words), rng.randint(3, 8))
        return " ".join(words[:n])

    @staticmethod
    def _case(s: str, rng: random.Random) -> str:
        r = rng.random()
        if r < 0.35:
            return s.lower()
        if r < 0.85:
            return s[:1].upper() + s[1:]
        return s.title()

    @staticmethod
    def subject(act, ctx: RenderContext, topic: str, rng: random.Random) -> str:
        if ctx.forwarded is not None:
            return "Fw: " + _strip_prefix(ctx.forwarded.subject)
        if ctx.parent is not None:
            return "Re: " + _strip_prefix(ctx.parent.subject)
        T = TemplateWriter
        sa = act.speech_act
        gist = T._gist(ctx.claim_text.get(act.claims[0], ""), rng) if act.claims else ""
        task = act.task or {}
        noun = task.get("noun") or ""
        when = ""
        if task.get("due") is not None:
            when = ctx.when(task["due"]).split(" at ")[0]
        if sa == "request" and noun:
            n = noun[4:] if noun.startswith("the ") and rng.random() < 0.5 else noun
            s = rng.choice([n, f"need {n}", f"{n} by {when}" if when else n, f"request - {n}", f"{n}?",
                            f"{n} for {when}" if when else f"{n} please"])
        elif sa == "propose":
            m = act.meeting or {}
            day = ctx.when(m["start"]).split(" at ")[0] if m.get("start") is not None else rng.choice(
                ["this week", "tomorrow", "next week"])
            s = rng.choice([f"meeting {day}", f"{topic} - {day}", f"{topic} mtg {day}", f"get together {day}?",
                            f"{topic} discussion", f"call re {topic}", f"{day} {topic} review"])
        elif sa == "social":
            plan, w = rng.choice(T.SOCIAL_PLANS), rng.choice(T.SOCIAL_WHEN)
            name = _first(ctx.recipient_names[0]) if ctx.recipient_names else ""
            s = " ".join(rng.choice(T.SOCIAL_SHAPES).format(plan=plan, when=w, name=name).split()).strip(" -")
            s = s if s not in ("?", "") else plan
        elif sa == "question":
            s = rng.choice([f"{gist}?" if gist else f"{topic}?", f"question on {topic}", f"{noun}?" if noun else
                            f"any word on {topic}?", f"{topic} question", f"quick q - {topic}"])
        elif gist:
            s = rng.choice([gist, gist, f"{topic}: {gist}", f"FYI - {gist}", f"{gist} (fyi)", f"update: {gist}"])
        else:
            s = rng.choice([f"{topic} update", f"{topic}", f"FYI {topic}", f"{topic} - latest", f"{topic} notes"])
        return T._case(s.strip(), rng)


class LLMWriter:
    """Natural-mode writer adapter (OpenAI-compatible endpoint). Builds the
    prompt from the writer-grid pieces (skeleton instruction, archetype style
    card summary) plus the authorized claim contents (no tags), then
    cleans the output with writer_grid.normalize_output. `chat` is
    injectable; the default is writer_grid.chat (live HTTP), so construct it
    only behind an explicit flag."""

    name = "llm"

    def __init__(self, url: str, model: str = "pkg-sim", cards: dict | None = None,
                 chat: Callable[..., dict] | None = None, max_tokens: int = 400, seed: int = 0,
                 no_think: bool = False) -> None:
        self.url, self.model, self.cards, self.max_tokens, self.seed = url, model, cards or {}, max_tokens, seed
        self.no_think = no_think
        if chat is None:
            from simulator.evaluation.writer_grid import chat as _chat
            chat = _chat
        self.chat = chat
        self.calls: list[dict] = []  # LLM I/O log, for replay

    def prompt(self, ctx: RenderContext) -> str:
        from simulator.evaluation.writer_grid import style_summary
        act = ctx.act
        status = "forward" if act.forward_of else ("reply" if ctx.parent is not None else "new")
        kind = {"reply": "a reply in an ongoing thread", "forward": "a forwarded message"}.get(status, "a new message")
        p = (f"Write one realistic email body from {ctx.sender_name} to {', '.join(ctx.recipient_names)}. "
             f"It is {kind}; its main speech act is '{act.speech_act}'.")
        if act.claims:
            p += ("\nIt must convey exactly these facts and no others, in the sender's own words:\n"
                  + "\n".join(f"- {ctx.claim_text[c]}" for c in act.claims))
        else:
            p += "\nIt must not state any concrete fact (no news, numbers, dates or plans)."
        if act.refs:
            p += ("\nIt may ask about, but not assert, these:\n"
                  + "\n".join(f"- {ctx.claim_text[c]}" for c in act.refs))
        if act.task and act.task.get("noun"):
            due = act.task.get("due")
            p += f"\nIt asks the recipient for {act.task['noun']}" + (f" by {ctx.when(due)}." if due else ".")
        card = self.cards.get(ctx.style)
        if card:
            p += f"\n\nMatch this writer's typical style: {style_summary(card)}"
        if ctx.avoid:
            p += ("\nDo not state any of the following; the sender has no evidence for them:\n"
                  + "\n".join(f"- {x}" for x in ctx.avoid))
        if ctx.parent is not None:
            p += f"\n\nThe message being replied to:\n{ctx.parent.body[:1500]}"
        if ctx.parent is None and ctx.forwarded is None:
            p += ("\nStart with one line 'Subject: ...' giving the subject line this sender would write, then a "
                  "blank line, then only the email body: no explanation, no notes.")
        else:
            p += "\nWrite only the email body: no subject line, no explanation, no notes."
        return p

    @staticmethod
    def split_subject(text: str) -> tuple[str | None, str]:
        """('Subject: X' first line, rest) -> (X, rest); (None, text) when there is no subject line."""
        lines = (text or "").lstrip().splitlines()
        if lines and lines[0].lower().startswith("subject:"):
            subj = lines[0].split(":", 1)[1].strip().strip('"')
            return (subj or None), "\n".join(lines[1:]).lstrip("\n")
        return None, text

    def render(self, ctx: RenderContext) -> Rendered:
        prompt = self.prompt(ctx)
        res = (self.chat(self.url, self.model, prompt, self.max_tokens, self.seed + ctx.attempt, no_think=True)
               if self.no_think else self.chat(self.url, self.model, prompt, self.max_tokens, self.seed + ctx.attempt))
        self.calls.append({"act_id": ctx.act.act_id, "attempt": ctx.attempt, "prompt": prompt, "response": res})
        own_subject, text = (self.split_subject(res.get("text") or "") if ctx.parent is None and ctx.forwarded is None
                             else (None, res.get("text") or ""))
        body = text.strip() + "\n"
        quoted_src = ctx.forwarded or ctx.parent
        if quoted_src is not None:
            body += "\n----- Original message -----\n" + quote(quoted_src.body) + "\n"
        subject = own_subject or TemplateWriter.subject(
            ctx.act, ctx, ctx.topic_title(ctx.act.topics[0]) if ctx.act.topics else "this", random.Random(ctx.act.act_id))
        return Rendered(subject=subject, body=body, writer=self.name, meta={"usage": res.get("usage", {})})
