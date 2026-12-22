"""Writer slot: render an authorized email act as subject + body.

Execution contract: proposal -> Auth_Lambda -> render -> surface audit -> commit or
regenerate. The writer receives only the authorized act (speech act, the
content of the claims it may assert, refs it may mention, thread context and
style), never the sender's whole H_i(t) or the world. Closed-world rule: it may
state only authorized claims.

Email text is real: it never carries claim tags. The harness keeps the record of what each message conveys.

 - `TemplateWriter`: deterministic, certified. Each asserted claim is
   rendered from its content, each mention as the object of a question.
   Variation (greeting, phrasing, sign-off) is seeded by the act id and
   shaped by the sender's style archetype.
 - `LLMWriter`: natural-mode adapter for an OpenAI-compatible endpoint,
   reusing the writer-grid prompt pieces and `normalize_output`. Disabled in
   tests (no live calls); the engine falls back to the template writer when
   its output fails the gate.

Writer voice (sim-v1.1). Each agent writes in its own voice, drawn once from
its own derived stream (`draw_voice`): a base style card (its style
archetype's card, else one sampled from the base corpus's cards by sender
count) jittered per agent (typical length log-normal, greeting / sign-off
rates logit-normal, questions per message log-normal) plus its own sampling
temperature. The LLM writer states the agent's voice in the prompt, samples at
the agent's temperature, shows the agent's own last k simulated emails as
voice examples, and seeds every call by (run seed, sender, act, attempt)
(`email_seed`): unique per email and independent of event order.

Template voice (sim-v1.2). The template writer (rule mode) writes in the same
per-agent voice: greeting and sign-off rates, typical length and questions per
message come from `draw_voice`, and the agent's phrasing habits from
`draw_habits`, its own derived stream: a preference over each phrase bank
(Dirichlet), lowercase and exclamation habits, claim layout (lines, bullets or
one paragraph), how often it opens with a speech-act phrase, and how it signs
its name. Each email draws from these per (run, sender, act, attempt). Claims
are stated verbatim, the added sentences carry no facts, and the subject line
is the sim-v1.1 one. The certified fallback (no voice in the context) renders
exactly as sim-v1.1.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass, field
from typing import Callable, Protocol

from simulator.channels.email import Message, quote

# Style archetypes: aggregate greeting/sign-off rates and verbosity only
#. Unknown ids fall back to "neutral". Author prior.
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

# Writer-voice base cards: aggregate statistics of calibration/personas/*.json (D_G-train senders; no
# message text). words = median words per message (the mean is dominated by a few very long messages);
# n = senders in the cluster (sampling weight). enron_high-questions_per_message_4 (6 senders, bulk mail)
# is left out.
VOICE_CARDS: dict[str, dict] = {
    "enron_high-reply_rate_0": {"corpus": "enron", "n": 2150, "words": 102, "greeting": 0.0349, "signoff": 0.35,
                                "questions": 1.521, "initiation": 0.6166, "recipients": 5.37},
    "enron_low-signoff_rate_1": {"corpus": "enron", "n": 2084, "words": 144, "greeting": 0.0233, "signoff": 0.0898,
                                 "questions": 6.532, "initiation": 0.9425, "recipients": 8.6},
    "enron_high-greeting_rate_2": {"corpus": "enron", "n": 490, "words": 136, "greeting": 0.717, "signoff": 0.4657,
                                   "questions": 3.901, "initiation": 0.8216, "recipients": 5.31},
    "enron_high-avg_recipients_3": {"corpus": "enron", "n": 139, "words": 85, "greeting": 0.0245, "signoff": 0.2665,
                                    "questions": 2.26, "initiation": 0.9272, "recipients": 132.2},
    "apache_core-contributor": {"corpus": "apache", "n": 4023, "words": 206, "greeting": 0.2935, "signoff": 0.297,
                                "questions": 2.153, "initiation": 0.3308, "recipients": 1.33},
    "apache_maintainer": {"corpus": "apache", "n": 1868, "words": 203, "greeting": 0.0934, "signoff": 0.1654,
                          "questions": 2.396, "initiation": 0.3112, "recipients": 1.21},
    "apache_newcomer": {"corpus": "apache", "n": 7587, "words": 131, "greeting": 0.4929, "signoff": 0.3667,
                        "questions": 1.402, "initiation": 0.736, "recipients": 1.28},
    "apache_occasional-contributor": {"corpus": "apache", "n": 4542, "words": 175, "greeting": 0.3895,
                                      "signoff": 0.3395, "questions": 1.9, "initiation": 0.495, "recipients": 1.31},
}

# Spreads of the per-agent voice around its base card (author priors; scenario generation.writer_voice
# overrides any of them). questions_cap bounds the base card's questions per message (the corpus figure
# counts quoted and bulk mail) before the per-agent jitter.
VOICE_DEFAULTS: dict = {"base_corpus": "enron", "length_sigma": 0.3, "rate_sd": 0.5, "questions_cap": 3.0,
                        "temp_mean": 0.8, "temp_sd": 0.1, "temp_min": 0.6, "temp_max": 1.0,
                        "examples": 2, "example_words": 80,
                        # template voice (sim-v1.2): habit concentration (Dirichlet alpha over each phrase bank),
                        # and the share of the agent's questions per message added as a content-free follow-up (the
                        # act itself carries the substantive questions; scenario writing.question_scale overrides)
                        "template_concentration": 0.4, "template_question_scale": 0.15,
                        # personal repertoire (H11): the chance that a person's own realization of a bank phrase
                        # carries a lead particle, a tail, a personal word swap, or spelled-out contractions
                        # [E3]; scenario writing.repertoire overrides
                        "template_repertoire": {"lead": 0.25, "tail": 0.2, "swap": 0.5, "expand": 0.25}}

# A person's own realization of a bank phrase (H11): people repeat their own wording; strangers rarely write the
# same string. Leads open a reply line, tails are a clause inside the person's own line (never an added
# sentence: length follows content), swaps are a person's word choices.
REPERTOIRE_LEADS = {"agree": ("OK, ", "Sure, ", "Great, ", "Right, ", "Yes, ", "Perfect, ", "Fine, "),
                    "regret": ("Ah, ", "Hmm, ", "Oh, "),
                    "social": ("Hey, ", "So, ", "Anyway, ", "Well, ")}
REPERTOIRE_LEAD_BANKS = {"accept": "agree", "acknowledge": "agree", "decline": "regret", "answer_none": "regret",
                         "social": "social", "social_line": "social"}
REPERTOIRE_TAILS = {"reply": (", thanks", ", thank you", ", appreciate it", ", cheers")}
REPERTOIRE_TAIL_BANKS = {"accept": "reply", "decline": "reply"}
REPERTOIRE_SWAPS = (("Thanks", ("Thank you", "Many thanks", "Thx", "Thanks much", "Thanks a lot",
                                "Much appreciated")),
                    ("thanks", ("thank you", "thx", "thanks much", "many thanks", "thanks a lot")),
                    ("Got it", ("Understood", "Gotcha", "Noted", "Copy that", "Makes sense", "Received", "All clear",
                                "Okay")),
                    ("Sounds good", ("Sounds great", "Good", "Sounds fine", "That works", "Fine by me", "Perfect",
                                     "Works")),
                    ("Hope", ("Hoping", "I hope", "Hopefully", "I trust")),
                    ("Sorry", ("Apologies", "Sorry about that", "My apologies", "Unfortunately")),
                    ("Will do", ("Can do", "On it", "Will get it done", "Consider it done", "I'll take care of it",
                                 "Happy to")),
                    ("Let me know", ("Tell me", "Just let me know", "Give me a shout", "Drop me a line", "Shout")))
REPERTOIRE_CONTRACTIONS = (("I'll", "I will"), ("can't", "cannot"), ("don't", "do not"), ("you're", "you are"),
                           ("I'm", "I am"), ("That's", "That is"), ("haven't", "have not"),
                           ("doesn't", "does not"), ("Here's", "Here is"), ("What's", "What is"), ("it's", "it is"))


def _logit(p: float) -> float:
    p = min(max(p, 0.005), 0.995)
    return math.log(p / (1 - p))


def draw_voice(run_seed: int, agent_id: str, style: str = "neutral", params: dict | None = None,
               writing: dict | None = None) -> dict:
    """The agent's writing voice, drawn once from its own derived stream (no other stream is touched,
    so rule-mode runs are unchanged). `writing`: the person's writing form from the society layer
    (society/conduct.writing_cross: the scenario's base form for the person's context times their style draw);
    required under writer_voice.source = archetype (v14), where it is the voice."""
    p = {**VOICE_DEFAULTS, **(params or {})}
    rng = random.Random(f"{run_seed}:voice:{agent_id}")
    if p.get("source") == "archetype":
        if writing is None:
            raise ValueError(f"{agent_id}: no writing form; the scenario must set generation.writing "
                             "(society/conduct.writing_cross)")
        # the person's phrasing habits (H11) belong to their voice: both writers read the same habits
        return {**_person_voice(rng, writing, p), "habits": draw_habits(run_seed, agent_id, p)}
    if style in VOICE_CARDS:
        base = style
    else:
        ids = sorted(k for k, c in VOICE_CARDS.items() if c["corpus"] == p["base_corpus"]) or sorted(VOICE_CARDS)
        base = rng.choices(ids, weights=[VOICE_CARDS[k]["n"] for k in ids])[0]
    c = VOICE_CARDS[base]
    sd = float(p["rate_sd"])
    sig = lambda x: 1 / (1 + math.exp(-x))  # noqa: E731
    temp = rng.gauss(float(p["temp_mean"]), float(p["temp_sd"]))
    return {"base": base,
            "words": round(c["words"] * math.exp(rng.gauss(0, float(p["length_sigma"])))),
            "greeting": round(sig(_logit(c["greeting"]) + rng.gauss(0, sd)), 3),
            "signoff": round(sig(_logit(c["signoff"]) + rng.gauss(0, sd)), 3),
            "questions": round(min(c["questions"], float(p["questions_cap"])) * math.exp(rng.gauss(0, sd)), 2),
            "initiation": c["initiation"], "recipients": c["recipients"],
            "temperature": round(min(max(temp, float(p["temp_min"])), float(p["temp_max"])), 3),
            "habits": draw_habits(run_seed, agent_id, p)}


# v14 voice source (generation.writer_voice.source = archetype; Decision 3, 2026-12-07: Enron custodians are not used
# for anything): the voice is the person's writing form from the society layer, the role x style cross
# (society/conduct.writing_cross): the scenario sets the base form per organization archetype, organization and role
# (generation.writing), the person's personality style (society/styles.py WRITING) shifts it, and the person's own
# draw spreads it. No length, greeting or question prior lives here. The Enron cards remain available only as the
# labeled adaptation condition writer_voice.source = enron_cards.
def _person_voice(rng: random.Random, w: dict, p: dict) -> dict:
    temp = rng.gauss(float(p["temp_mean"]), float(p["temp_sd"]))
    return {"base": "society", "verbosity": float(w["verbosity"]), "greeting": float(w["greeting"]),
            "signoff": float(w["signoff"]), "questions": float(w["questions"]),
            "initiation": None, "recipients": None,
            "temperature": round(min(max(temp, float(p["temp_min"])), float(p["temp_max"])), 3)}


def content_words(ctx: "RenderContext") -> int:
    """Words of what the email has to say: its facts, its asks and its request, as the writer is given them."""
    act = ctx.act
    texts = [ctx.claim_text.get(c, c) for c in (*act.claims, *act.refs)]
    if (act.task or {}).get("noun"):
        texts.append(str(act.task["noun"]))
    return sum(len(str(t).split()) for t in texts)


def email_form(ctx: "RenderContext") -> dict | None:
    """This email's form, drawn once per act from the sender's voice (same draw for every attempt and for both
    writers, so a regeneration or a fallback keeps the person's form): greet, sign off, follow-up question, and
    the length the sender would naturally use. Length is a preference conditional on content, never a quota:
    preferred words = the person's verbosity x (words of the email's content + the words its speech act needs to
    frame it, writing.act_words) x a per-email spread (writing.length_sigma). The template never pads to it; the
    LLM writer is told to use fewer words when the content needs fewer. Absent scenario values: no framing words,
    no spread."""
    v = ctx.voice
    if v is None:
        return None
    f = (ctx.voice_params or {}).get("form") or {}
    act = ctx.act
    rng = random.Random(f"{ctx.run_seed}:form:{act.sender}:{act.act_id}")
    sa = "forward" if act.forward_of is not None else act.speech_act
    sig = float(f.get("length_sigma", 0.0))
    need = content_words(ctx) + float((f.get("act_words") or {}).get(sa, 0.0))
    words = max(1, round(float(v.get("verbosity", 1.0)) * need * math.exp(rng.gauss(0.0, sig) - 0.5 * sig * sig)))
    qs = float(f.get("question_scale", VOICE_DEFAULTS["template_question_scale"]))
    out = {"greet": rng.random() < float(v["greeting"]), "signoff": rng.random() < float(v["signoff"]),
           "words": words, "speech_act": sa, "verbosity": float(v.get("verbosity", 1.0)),
           "followup": (sa in ("inform", "answer", "propose")
                        and rng.random() < 1 - math.exp(-float(v["questions"]) * qs))}
    # exclamation is a per-email decision from the person's habit (H12): both writers follow the same draw
    out["exclaim"] = rng.random() < float(((v.get("habits") or {}).get("exclaim", 0.0)))
    return out


def form_text(form: dict) -> str:
    """The email's form as the LLM writer's style instruction: a preference conditional on content, not a quota."""
    out = [f"For this content the sender would naturally write up to about {form['words']} words of their own. "
           "Use fewer if the content needs fewer; never add content, filler or pleasantries to reach a length."]
    out.append("Open with a short greeting line." if form["greet"] else "No greeting line: start with the content.")
    out.append("Close with a sign-off and the sender's name." if form["signoff"]
               else "No sign-off line.")
    if form["followup"]:
        out.append("End with a short follow-up question that states no new fact.")
    if "exclaim" in form:
        out.append("One exclamation mark is natural here." if form["exclaim"]
                   else "End no sentence with an exclamation mark.")
    return " ".join(out)


def voice_summary(v: dict) -> str:
    """The agent's voice in the writer grid's style-summary format (writer_grid.style_summary)."""
    return (
        f"Typical message length: {v['words']:.0f} words. "
        f"Greets the recipient {v['greeting']*100:.0f}% of the time, "
        f"signs off formally {v['signoff']*100:.0f}% of the time. "
        f"Asks {v['questions']:.2f} questions per message on average. "
        f"Initiates (rather than replies to) {v['initiation']*100:.0f}% of the time, "
        f"typically addressing {v['recipients']:.1f} recipients."
    )


# Template phrase banks (sim-v1.2; author-written, no corpus text). Every phrase is content-free: it states
# no world fact. {n}: addressee (first name or a group word), {topic}, {when}, {noun}, {by}: act fields.
PHRASE_BANKS: dict[str, list[str]] = {
    "greeting": ["Hi {n},", "Hello {n},", "{n},", "Hey {n},", "Dear {n},", "{n} -", "Morning {n},", "Hi {n} -",
                 "Good morning {n},", "Hi there {n},"],
    "group": ["all", "everyone", "team", "folks", "both"],
    "signoff": ["Best,", "Thanks,", "Regards,", "Cheers,", "Thank you,", "Thanks!", "Best regards,", "Take care,",
                "Many thanks,", "Talk soon,", "Thx,", "Rgds,"],
    "name_formal": ["{first}", "{full}", "{initials}"],
    "name_bare": ["-{i}", "-{first}", "{first}", "{lower}", "{initials}", "- {first}"],
    "bullet": ["", "- ", "* ", "o "],
    "vocative_sep": [", ", " - ", " -- "],
    "forward": ["Forwarding this, thought you should see it.", "See below.", "Sharing in case useful.",
                "FYI, see below.", "Passing this on.", "Thought you'd want this.", "See the note below.",
                "For your files.", "{n} - see below.", "Worth a look.", "Fwding for your info."],
    "inform": ["FYI:", "Quick update:", "Heads up:", "For your awareness:", "Passing this along:", "FYI -",
               "Update:", "Just so you know:", "{n} - quick note:", "A quick update on {topic}:", "Wanted you to know:",
               "Some news on {topic}:", "Note:"],
    "ask": ["Could you send me {noun}{by}?", "Can you put together {noun}{by}?",
            "Would you be able to get me {noun}{by}?", "Please send over {noun}{by}.",
            "When you get a chance, could you send {noun}{by}?", "I need {noun}{by} - can you help?",
            "Can I get {noun} from you{by}?", "Could you pull together {noun}{by}?", "Please get me {noun}{by}.",
            "{n}, can you send {noun}{by}?", "Any chance you could get me {noun}{by}?",
            "Would you mind sending {noun}{by}?"],
    "ref_lead": ["Re: ", "Regarding: ", "Ref: ", "Background: "],
    "check": ["Is this right?", "Can you confirm this?", "Have you heard this?", "Is this accurate?",
              "Can you verify this?", "Do you know if this is true?", "Is this correct?", "Can you check this?",
              "Any idea if this is right?", "True?"],
    "ask_topic": ["Any news on {topic}?", "Do you know anything more about {topic}?", "What's the latest on {topic}?",
                  "Have you heard anything on {topic}?", "Where are we on {topic}?", "Anything new on {topic}?",
                  "Any update on {topic}?", "What do you know about {topic}?", "How are things on {topic}?",
                  "Heard anything about {topic}?", "{n}, any news on {topic}?"],
    "answer": ["Here's what I have:", "To answer your question:", "On your question:", "Sure,", "Here you go:",
               "What I know:", "Short answer:", "On {topic}:", "Here's where it stands:", "Per your question:"],
    "answer_none": ["Sorry, nothing on {topic} from my side yet.", "I haven't heard anything about {topic}.",
                    "Don't know, sorry. Will let you know if I hear.", "Nothing new on {topic} that I know of.",
                    "No news on {topic} here.", "Haven't heard, sorry.", "Not sure, {n}. I'll ask around.",
                    "I don't know yet. Will pass on anything I hear.", "Nothing on my end yet."],
    "propose": ["Can we meet {when} to go over {topic}?", "Let's get together {when} about {topic}.",
                "Proposing a meeting {when} on {topic}.", "Do you have time {when} to talk about {topic}?",
                "Can we sit down {when} on {topic}?", "How about {when} to cover {topic}?",
                "Let's meet {when} on {topic}.", "Are you free {when} to discuss {topic}?",
                "Could we find time {when} for {topic}?"],
    "accept": ["Works for me.", "Sounds good.", "Will do.", "Happy to.", "Yes, that works.", "Sure, no problem.",
               "OK, will do.", "Count me in.", "That's fine.", "Sounds good, {n}.", "Yes.", "No problem.",
               "Fine by me.", "Will get on it.", "Sure thing."],
    "decline": ["Sorry, I can't make that work.", "Unfortunately that doesn't work for me.",
                "I'll have to pass on this one.", "Sorry, not possible on my end.", "Can't do it, sorry.",
                "Sorry {n}, I can't.", "That won't work for me, unfortunately.", "I'm not able to, sorry.",
                "Have to say no on this one.", "Not going to be able to, sorry."],
    "acknowledge": ["Thanks, got it.", "Received, thank you.", "Got it, thanks.", "Thanks for the note.", "Noted.",
                    "Thanks {n}.", "Got it.", "Thanks.", "Thank you.", "Will do, thanks.", "OK, thanks.",
                    "Many thanks.", "Thanks for letting me know.", "Appreciate it.", "Got it - thanks {n}.",
                    "Thanks, {n}.", "Understood.", "Thanks for the heads up.", "Received.", "OK."],
    "social": ["Hope you're doing well.", "How's your week going?", "Hope all is good on your end.", "Long week!",
               "Good to hear from you.", "How are things?", "Hope things are going well.", "Hi {n}, how are you?",
               "How was your weekend?", "Been a while!", "Hope you're well, {n}.", "Busy week here.",
               "Just checking in."],
    "social_line": ["Let's grab lunch sometime soon.", "Say hi to everyone for me.", "Talk soon.",
                    "Hope the weekend treats you well.", "We should catch up properly.", "Let's get a drink soon.",
                    "Give me a call sometime.", "Take it easy.", "Have a good one.", "Let's catch up next week.",
                    "Miss working with you.", "Enjoy the weekend."],
    "closer": ["Let me know if you have any questions.", "Happy to discuss.", "Will keep you posted.", "More soon.",
               "Thanks for your help.", "Appreciate it.", "Call me if easier.", "Let me know.",
               "Let me know if you need anything else.", "Thanks again.", "Talk later.", "Happy to help.",
               "Shout if anything is unclear.", "More when I have it.", "Thanks in advance."],
    "followup": ["Any thoughts?", "Does that work for you?", "Make sense?", "Questions?", "Agree?",
                 "What do you think?", "OK?", "Can you let me know?", "Sound right?", "Anything I'm missing?"],
}


def _dirichlet(rng: random.Random, k: int, alpha: float) -> list[float]:
    g = [rng.gammavariate(alpha, 1.0) for _ in range(k)]
    s = sum(g) or 1.0
    return [x / s for x in g]


def draw_habits(run_seed: int, agent_id: str, params: dict | None = None) -> dict:
    """The person's phrasing habits, drawn once from their own derived streams (no other stream is touched):
    a Dirichlet preference over every phrase bank (each person favors a few phrasings), typographic and
    layout habits as Beta draws (author priors), and their personal phrasing (H11, draw_phrasing). They are
    part of the person's voice (draw_voice), so both writers read the same habits: the template realizes
    them, the LLM writer is told them (phrasing_text)."""
    p = {**VOICE_DEFAULTS, **(params or {})}
    rng = random.Random(f"{run_seed}:template_habits:{agent_id}")
    alpha = float(p["template_concentration"])
    pref = {b: _dirichlet(rng, len(PHRASE_BANKS[b]), alpha) for b in sorted(PHRASE_BANKS)}
    return {"pref": pref,
            "lower": rng.betavariate(0.6, 6.0),  # starts its own phrases in lowercase
            "exclaim": rng.betavariate(0.8, 8.0),  # ends a phrase with "!" instead of "."
            "opener": rng.betavariate(4.0, 2.0),  # opens an inform / answer with a speech-act phrase
            "greet_blank": rng.betavariate(5.0, 1.5),  # blank line after the greeting
            "bare": rng.betavariate(4.0, 1.5),  # signs with a bare name or initial when not signing off formally
            "vocative": rng.betavariate(1.5, 3.0),  # names the recipient in its first sentence when not greeting
            "vocative_front": rng.betavariate(2.0, 2.0),  # ... in front ("John, ...") rather than at the end
            "join": rng.betavariate(1.5, 3.0),  # several claims in one paragraph instead of one per line
            "phrasing": draw_phrasing(run_seed, agent_id, p)}


_FIXED_BANKS = ("greeting", "signoff", "group", "name_formal", "name_bare", "bullet", "vocative_sep", "ref_lead")


def draw_phrasing(run_seed: int, agent_id: str, params: dict | None = None) -> dict:
    """The person's own wording (H11), drawn once from their own stream: a contraction habit, personal word
    swaps, and their own realization of each bank phrase (an act-appropriate lead particle, a tail clause inside
    the line -- never an added sentence). The person then repeats their own wording; two people rarely produce
    the same string, while the bare form keeps most mass so common replies still recur. Compact: `own` keeps only
    the phrases the person words differently from the bank. Rates: VOICE_DEFAULTS template_repertoire, overridden
    by the scenario (generation.writing.repertoire)."""
    p = {**VOICE_DEFAULTS, **(params or {})}
    rates = {**VOICE_DEFAULTS["template_repertoire"], **p.get("template_repertoire", {}),
             **((p.get("form") or {}).get("repertoire") or {})}
    rng = random.Random(f"{run_seed}:repertoire:{agent_id}")
    expand = rng.random() < float(rates["expand"])  # spells out contractions (a person-level habit)
    swaps = {old: rng.choice(new) for old, new in REPERTOIRE_SWAPS if rng.random() < float(rates["swap"])}
    own: dict = {}
    for bank in sorted(PHRASE_BANKS):
        for i, tpl in enumerate(PHRASE_BANKS[bank]):
            s = tpl
            if bank in _FIXED_BANKS:
                continue
            if swaps:  # one pass: a swapped word is never swapped again
                s = re.sub(r"\b(" + "|".join(re.escape(o) for o in sorted(swaps, key=len, reverse=True)) + r")\b",
                           lambda m: swaps[m.group(1)], s)
            if expand:
                for c, full in REPERTOIRE_CONTRACTIONS:
                    s = re.sub(rf"\b{re.escape(c)}\b", full, s)
                    s = re.sub(rf"\b{re.escape(c[:1].upper() + c[1:])}\b", full[:1].upper() + full[1:], s)
            kind = REPERTOIRE_LEAD_BANKS.get(bank)
            if kind and rng.random() < float(rates["lead"]) and "{" not in s[:3]:
                lead = rng.choice(REPERTOIRE_LEADS[kind])
                s = lead + (s if s.startswith(("I ", "I'")) else s[:1].lower() + s[1:])
            if bank in REPERTOIRE_TAIL_BANKS and rng.random() < float(rates["tail"]) and s[-1:] in ".!":
                tail = rng.choice(REPERTOIRE_TAILS[REPERTOIRE_TAIL_BANKS[bank]])
                if not re.search(r"[.!?]\s", s) and "thank" not in s.lower() and "{" not in s:
                    s = s[:-1] + tail + s[-1]  # "Works for me, thanks."
            if s != tpl:
                own.setdefault(bank, {})[str(i)] = s
    return {"expand": expand, "swaps": swaps, "own": own}


def realize_phrasing(phrasing: dict) -> dict:
    """Every bank phrase in the person's own wording."""
    own = phrasing.get("own") or {}
    return {b: [own.get(b, {}).get(str(i), t) for i, t in enumerate(PHRASE_BANKS[b])] for b in PHRASE_BANKS}


def personal_repertoire(run_seed: int, agent_id: str, params: dict | None = None) -> dict:
    """The person's own realization of every bank phrase (H11)."""
    return realize_phrasing(draw_phrasing(run_seed, agent_id, params))


# the acts whose whole content can be one bank phrase: only there the LLM writer is told the person's wording (H12)
REPLY_PHRASE_ACTS = {"accept": "accept", "acknowledge": "acknowledge", "decline": "decline", "social": "social"}


def phrasing_text(habits: dict, speech_act: str) -> str:
    """The person's phrasing as the LLM writer's instruction (H12): their own wording only for an act whose whole
    content can be that phrase (accept, acknowledge, decline, social), stated conditionally, and their contraction
    and lowercase habits. Never a vocabulary list, never words to add: a word list made the models insert the words
    as stand-alone filler sentences ("Gotcha. On it.")."""
    ph = habits.get("phrasing") or {}
    out = []
    bank = REPLY_PHRASE_ACTS.get(speech_act)
    if bank:
        real = realize_phrasing(ph)[bank]
        pref = habits["pref"][bank]
        top = re.sub(r"\{\w+\}", "...", real[max(range(len(real)), key=lambda i: pref[i])]).strip()
        kind = "a short social note" if bank == "social" else "a short reply"
        out.append(f'If this is {kind}, the sender would word it like: "{top}".')
    if ph.get("expand"):
        out.append('They spell out contractions ("do not", "I will").')
    x = float(habits.get("lower", 0))
    if x >= 0.3:
        out.append("They often start sentences in lowercase.")
    elif x >= 0.12:
        out.append("They sometimes start sentences in lowercase.")
    return " ".join(out)


_FILLER_LEADS = ("ok", "okay", "sure", "great", "right", "yes", "perfect", "fine", "ah", "hmm", "oh", "hey", "so",
                 "anyway", "well")
_FILLER_TAILS = ("thanks", "thank you", "appreciate it", "cheers", "thx", "thanks much", "many thanks")


def _filler_norm(s: str, strip: bool = False, leads: bool = True) -> str:
    """Lowercased words of a sentence; strip=True also drops one trailing thanks-clause and (leads=True) one
    leading particle."""
    t = " ".join(re.sub(r"[^a-z' ]+", " ", s.lower().replace("’", "'")).split())
    if strip and leads:
        for lead in _FILLER_LEADS:
            if t.startswith(lead + " "):
                t = t[len(lead) + 1:]
                break
    if strip:
        for tail in _FILLER_TAILS:
            if t.endswith(" " + tail):
                t = t[: -len(tail) - 1]
                break
    return t


def _filler_vocab() -> frozenset:
    """Acknowledgement phrases and substitute words, never the thanks family (a closing "Thanks," is a sign-off)."""
    v = set()
    for bank in ("acknowledge", "accept"):
        for t in PHRASE_BANKS[bank]:
            if "{" not in t:
                v.add(_filler_norm(t))
                v.add(_filler_norm(t, strip=True, leads=False))
    for old, new in REPERTOIRE_SWAPS:
        if old.lower().startswith(("got it", "sounds good", "will do")):
            v.add(_filler_norm(old))
            v.update(_filler_norm(n) for n in new)
    return frozenset(x for x in v if x and not x.startswith(("thank", "thx", "many", "much appreciated",
                                                             "appreciate")))


FILLER_VOCAB = _filler_vocab()
_SENT = re.compile(r"[^.!?\n]+[.!?]*")


def filler_sentences(own: str, speech_act: str) -> list[str]:
    """Stand-alone sentences that are only an acknowledgement phrase or a substitute word ("Gotcha.", "Noted.",
    "Good!") and not the act's content (H12): every such sentence in a content act; in a reply act (accept,
    acknowledge, decline, social), every one after the first, which may be the reply itself."""
    found = [m.group(0).strip() for m in _SENT.finditer(own or "")]
    hits = [x for x in found if x and (_filler_norm(x) in FILLER_VOCAB or _filler_norm(x, strip=True) in FILLER_VOCAB)]
    if speech_act in REPLY_PHRASE_ACTS and hits:
        hits = hits[1:]
    return hits


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    k, t, L = 0, rng.random(), math.exp(-lam)
    while t > L:
        k += 1
        t *= rng.random()
    return k


def email_seed(run_seed: int, sender: str, act_id: str, attempt: int) -> int:
    """Per-email sampling seed (31 bits): a hash of (run, sender, act) in the high 27 bits and the attempt
    in the low 4 (seed % 16 == attempt for attempt < 16), so it is unique per (run, sender, act, attempt),
    independent of event order, and a replay log shows which attempt a call was."""
    h = int.from_bytes(hashlib.sha256(f"{run_seed}:{sender}:{act_id}".encode()).digest()[:4], "big")
    return ((h & 0x07FFFFFF) << 4) | (min(int(attempt), 15) & 0xF)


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
    stress: tuple[str, ...] = ()  # intended facts an earlier draft did not convey: the writer states them plainly
    voice: dict | None = None  # the sender's own voice (draw_voice); filled only for writers with wants_voice
    own_examples: tuple[str, ...] = ()  # the sender's own last emails (voice examples), oldest first
    run_seed: int = 0  # the run's seed (template voice: habits and per-email draws)
    voice_params: dict | None = None  # the run's writer-voice parameters (generation.writer_voice)
    persona: dict | None = None  # v14 writer context (slots/persona.py): sender, recipients, work, situation, style
    manner: str | None = None  # v14: how this person writes (persona.manner; E3 fallback lines)


@dataclass
class Rendered:
    subject: str
    body: str
    writer: str
    meta: dict = field(default_factory=dict)


class Writer(Protocol):
    name: str

    def render(self, ctx: RenderContext) -> Rendered: ...


_SENDER_SLOT = re.compile(r"\[\s*(?:your|my|sender['’]?s?)\s+(?:full\s+)?name\s*\]", re.I)
_RECIPIENT_SLOT = re.compile(r"\[\s*(?:(?:recipient|recipients|addressee)['’]?s?\s+)?(?:first\s+|full\s+)?name\s*\]",
                             re.I)


def fill_identity_slots(text: str, sender_name: str, recipient_names: list[str]) -> tuple[str, int]:
    """Fill the name slots a writer model left unfilled with the names it was given: [Your Name] -> the sender's
    name, [Name] / [Recipient's Name] -> the one addressee's first name ('all' for several). These names are the
    exchange's identity (form, never a fact). Value slots ([NUMBER], [Phone], [Date]) are not guessed: the
    simulation strikes their lines (Simulation.repair). Returns (text, slots filled)."""
    n = 0

    def sub(pat, value, t):
        nonlocal n
        t2, k = pat.subn(value.replace("\\", r"\\"), t)
        n += k
        return t2

    if sender_name:
        text = sub(_SENDER_SLOT, sender_name, text)
    firsts = [_first(x) for x in recipient_names if x]
    text = sub(_RECIPIENT_SLOT, firsts[0] if len(firsts) == 1 and firsts[0] else "all", text)
    return text, n


def _first(name: str) -> str:
    return name.split()[0] if name else ""


_HEAD_STOP = {"a", "an", "the", "on", "of", "in", "to", "for", "and", "at", "by", "with", "this", "that", "across", "from",
              "is", "are", "as", "its", "their", "our", "my", "into", "over", "after", "before", "or", "but"}


def _headline(text: str, words: int = 7) -> str:
    """A claim's text as a subject line: its first clause, at most `words` words, no dangling function word."""
    w = re.split(r"[.;:!?\n]", text.strip(), maxsplit=1)[0].split()[:words]
    while w and w[-1].lower().strip(",") in _HEAD_STOP:
        w.pop()
    return " ".join(w).rstrip(",")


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

    wants_voice = True  # sim-v1.2: the simulation fills ctx.voice (not own_examples) for this writer
    wants_examples = False
    voice_humans_only = True  # automated identities and lists keep the sim-v1.1 (certified) text

    def __init__(self) -> None:
        self._habits: dict[tuple, dict] = {}

    def render(self, ctx: RenderContext) -> Rendered:
        """Without a voice in the context (the certified fallback) the email is exactly sim-v1.1's; with one,
        the body is written in the sender's voice and the subject stays sim-v1.1's."""
        act = ctx.act
        rng = random.Random(f"{act.act_id}:{ctx.attempt}")
        topic = ctx.topic_title(act.topics[0]) if act.topics else "this"
        lines = self._lines_v11(ctx, rng, topic)
        subject = self.subject(act, ctx, topic, rng)
        if ctx.voice is not None:
            lines = self._lines_voiced(ctx, topic)
        body = "\n".join(lines).strip() + "\n"
        quoted_src = ctx.forwarded or ctx.parent
        if quoted_src is not None:
            label = "Forwarded message" if ctx.forwarded is not None else f"On {ctx.when(quoted_src.date)}, {ctx.quoted_sender_name} wrote"
            body += f"\n----- {label} -----\n" + quote(quoted_src.body) + "\n"
        return Rendered(subject=subject, body=body, writer=self.name)

    def habits_of(self, ctx: RenderContext) -> dict:
        key = (ctx.run_seed, ctx.act.sender)
        h = self._habits.get(key)
        if h is None:
            base = (ctx.voice or {}).get("habits") or draw_habits(ctx.run_seed, ctx.act.sender, ctx.voice_params)
            h = self._habits[key] = {**base, "real": realize_phrasing(base["phrasing"])}
        return h

    def _lines_voiced(self, ctx: RenderContext, topic: str) -> list[str]:
        act, v = ctx.act, ctx.voice
        h = self.habits_of(ctx)
        p = {**VOICE_DEFAULTS, **(ctx.voice_params or {})}
        rng = random.Random(f"{ctx.run_seed}:template:{act.sender}:{act.act_id}:{ctx.attempt}")
        sa = act.speech_act
        firsts = [_first(n) for n in ctx.recipient_names]

        def pick(bank: str) -> str:
            return rng.choices(h["real"][bank], weights=h["pref"][bank])[0]

        addressee = firsts[0] if len(firsts) == 1 and firsts[0] else pick("group")
        due = (act.task or {}).get("due")
        m = act.meeting or {}
        fields = {"n": addressee, "topic": topic, "noun": (act.task or {}).get("noun") or f"an update on {topic}",
                  "by": f" by {ctx.when(due)}" if due is not None else "",
                  "when": ctx.when(m["start"]) if m.get("start") is not None else "this week"}

        named = {"done": False}  # the addressee is already named (greeting or a phrase with {n})
        ex = {"left": 0}  # one exclamation mark when the email's form draws it (H12)
        personal = len(firsts) == 1 and bool(firsts[0])

        def phrase(bank: str) -> str:
            tpl = pick(bank)
            s = tpl.format(**fields)
            if "{n}" in tpl:
                named["done"] = True
            elif personal and not named["done"] and bank not in ("greeting", "signoff") and \
                    rng.random() < h["vocative"]:
                named["done"] = True  # addresses the recipient by name in its first sentence
                if rng.random() < h["vocative_front"]:
                    s = f"{addressee}{pick('vocative_sep')}" + (s[:1].lower() + s[1:] if s[1:2].islower() else s)
                elif s[-1:] in ".?!":
                    s = f"{s[:-1]}, {addressee}{s[-1]}"
            if ex["left"] and s.endswith(".") and not s.endswith("..") and bank not in ("greeting", "signoff"):
                s = s[:-1] + "!"
                ex["left"] = 0
            if not s.startswith(addressee) and s[:1].isupper() and s[1:2].islower() and rng.random() < h["lower"]:
                s = s[:1].lower() + s[1:]
            return s

        claims = [ctx.claim_text.get(c, c) for c in act.claims]

        def claim_lines() -> list[str]:
            if len(claims) < 2:
                return list(claims)
            bullet = pick("bullet")
            if bullet:
                return [bullet + c for c in claims]
            if rng.random() < h["join"]:
                return [" ".join(claims)]
            return list(claims)

        def opener(bank: str) -> list[str]:
            return [phrase(bank)] if rng.random() < h["opener"] else []

        form = email_form(ctx)
        ex["left"] = 1 if form.get("exclaim") else 0
        lines: list[str] = []
        if form["greet"]:
            lines.append(phrase("greeting"))
            named["done"] = True
            if rng.random() < h["greet_blank"]:
                lines.append("")
        if act.forward_of is not None:
            lines.append(phrase("forward"))
            lines.extend(claim_lines())
        elif sa == "inform":
            lines.extend(opener("inform") if claims else [phrase("inform")])
            lines.extend(claim_lines())
        elif sa == "request":
            lines.append(phrase("ask"))
            lines.extend(claim_lines())
            lead = pick("ref_lead")
            lines.extend(lead + ctx.claim_text.get(c, c) for c in act.refs)
        elif sa == "question":
            if act.refs:
                lines.append(phrase("check"))
                lines.extend(ctx.claim_text.get(c, c) for c in act.refs)
            else:
                lines.append(phrase("ask_topic"))
            lines.extend(claim_lines())
        elif sa == "answer":
            if claims:
                lines.extend(opener("answer"))
                lines.extend(claim_lines())
            else:
                lines.append(phrase("answer_none"))
        elif sa == "propose":
            lines.append(phrase("propose"))
            lines.extend(claim_lines())
        elif sa in ("accept", "decline", "acknowledge", "social"):
            lines.append(phrase(sa))
            lines.extend(claim_lines())
        else:
            lines.extend(claim_lines())
        if not any(ln.strip() for ln in lines):
            lines.append(phrase("acknowledge"))

        # length follows the content: the template never pads toward a length (content-free filler is itself a
        # simulator tell); the person's habit of a follow-up question (email_form) is the only addition
        extra: list[str] = []
        if form["followup"]:
            extra.append(phrase("followup"))
        if extra:
            if rng.random() < h["join"]:
                lines[-1] = (lines[-1] + " " + " ".join(extra)) if lines and lines[-1] else " ".join(extra)
            else:
                lines.extend(extra)

        name = ctx.sender_name or ""
        first = _first(name)
        parts = name.split()
        names = {"first": first, "full": name, "i": first[:1], "lower": first.lower(),
                 "initials": "".join(x[:1] for x in parts).upper()}
        if first and form["signoff"]:
            lines.append("")
            lines.append(phrase("signoff"))
            lines.append(pick("name_formal").format(**names))
        elif first and rng.random() < h["bare"]:
            lines.append(pick("name_bare").format(**names))
        if ctx.org_signature:
            lines.append(ctx.org_signature)
        return lines

    def _lines_v11(self, ctx: RenderContext, rng: random.Random, topic: str) -> list[str]:
        """The sim-v1.1 body lines (the certified fallback's text; also advances `rng` to the subject draw)."""
        act = ctx.act
        style = STYLE_ARCHETYPES.get(ctx.style, STYLE_ARCHETYPES["neutral"])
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
        return lines

    @staticmethod
    def subject(act, ctx: RenderContext, topic: str, rng: random.Random) -> str:
        """The certified template's subject (fallback only). Real subject lines are the writer model's job:
        the LLM writer writes its own, learned from real mail (calibration/build_lora_data.py)."""
        if ctx.forwarded is not None:
            return "Fw: " + _strip_prefix(ctx.forwarded.subject)
        if ctx.parent is not None:
            return "Re: " + _strip_prefix(ctx.parent.subject)
        sa = act.speech_act
        title = topic[:1].upper() + topic[1:]
        # A subject names what the email is about: the first authorized claim, shortened. Topic-only subjects
        # ("Credit", "Deals update") recur between the same people and make conversations inseparable by subject.
        head = _headline(ctx.claim_text.get(act.claims[0], "")) if act.claims else ""
        if sa == "request":
            noun = (act.task or {}).get("noun") or title
            return rng.choice([f"Request: {noun}", f"{noun[:1].upper() + noun[1:]}", f"Need {noun}"])
        if sa == "question":
            return rng.choice([f"Question re {topic}", f"{title}?", f"Quick question - {topic}"])
        if sa == "propose":
            return rng.choice([f"Meeting: {topic}", f"Sync on {topic}", f"{title} discussion"])
        if sa == "social":
            if head:
                return rng.choice(["Hi", head, "Hello!", head, f"{title}: {head}"])
            return rng.choice(["Hi", "Catching up", "Hello!", "Quick hello", title])
        if head:
            return rng.choice([head, f"FYI: {head}", f"{title}: {head}", f"{title} - {head}"])
        return rng.choice([f"FYI: {topic}", title, f"Update - {topic}", f"{title} update"])


class LLMWriter:
    """Natural-mode writer adapter (OpenAI-compatible endpoint). Builds the
    prompt from the writer-grid pieces (skeleton instruction, archetype style
    card summary) plus the authorized claim contents (no tags), then
    cleans the output with writer_grid.normalize_output. `chat` is
    injectable; the default is writer_grid.chat (live HTTP), so construct it
    only behind an explicit flag."""

    name = "llm"
    wants_voice = True  # the simulation fills ctx.voice and ctx.own_examples for this writer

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
        """Built by writer_grid.sim_prompt, the function the writer grid scores (one prompt, two users)."""
        from simulator.evaluation.writer_grid import sim_prompt, style_summary
        act = ctx.act
        status = "forward" if act.forward_of else ("reply" if ctx.parent is not None else "new")
        task = None
        if act.task and act.task.get("noun"):
            due = act.task.get("due")
            task = f"\nIt asks the recipient for {act.task['noun']}" + (f" by {ctx.when(due)}." if due else ".")
        context = None
        if ctx.persona is not None:  # v14 writer context; Enron voice cards only as an explicit adaptation condition
            from simulator.slots.persona import context_text
            context = context_text(ctx.persona, ctx.manner)
            style = (voice_summary(ctx.voice) if ctx.voice is not None and (ctx.voice_params or {}).get("source")
                     == "enron_cards" else None)
        elif ctx.voice is not None and "words" in ctx.voice:  # Enron-card voice
            style = voice_summary(ctx.voice)
        elif ctx.voice is not None:
            style = None  # society voice: the form and phrasing below
        else:
            card = self.cards.get(ctx.style)
            style = style_summary(card) if card else None
        if ctx.voice is not None and (ctx.voice_params or {}).get("source") == "archetype":
            style = form_text(email_form(ctx))  # v14: the person's form for this email, the draw the template follows
            if ctx.voice.get("habits"):  # H11: the person's own phrasing, the habits the template realizes
                style = (style + " " + phrasing_text(ctx.voice["habits"], act.speech_act)).strip()
        return sim_prompt(status, act.speech_act, ctx.sender_name, list(ctx.recipient_names),
                          [ctx.claim_text[c] for c in act.claims], [ctx.claim_text[c] for c in act.refs], task,
                          style, list(ctx.avoid or ()),
                          ctx.parent.body if ctx.parent is not None else None,
                          want_subject=ctx.parent is None and ctx.forwarded is None,
                          examples=list(ctx.own_examples) or None, context=context,
                          stress=list(ctx.stress or ()))

    @staticmethod
    def split_subject(text: str) -> tuple[str | None, str]:
        from simulator.evaluation.writer_grid import split_subject
        return split_subject(text)

    def render(self, ctx: RenderContext) -> Rendered:
        prompt = self.prompt(ctx)
        seed = email_seed(self.seed, ctx.act.sender, ctx.act.act_id, ctx.attempt)
        kw = {}
        if self.no_think:
            kw["no_think"] = True
        if ctx.voice is not None:
            kw["temperature"] = ctx.voice["temperature"]
        res = self.chat(self.url, self.model, prompt, self.max_tokens, seed, **kw)
        self.calls.append({"act_id": ctx.act.act_id, "attempt": ctx.attempt, "seed": seed,
                           "temperature": kw.get("temperature"), "prompt": prompt, "response": res})
        own_subject, text = (self.split_subject(res.get("text") or "") if ctx.parent is None and ctx.forwarded is None
                             else (None, res.get("text") or ""))
        # plain-text mail has no markdown: a line's trailing spaces (a markdown hard break) are chat-format residue
        text, filled = fill_identity_slots(text, ctx.sender_name, list(ctx.recipient_names))
        body = "\n".join(line.rstrip() for line in text.strip().splitlines()) + "\n"
        quoted_src = ctx.forwarded or ctx.parent
        if quoted_src is not None:
            body += "\n----- Original message -----\n" + quote(quoted_src.body) + "\n"
        subject = own_subject or TemplateWriter.subject(
            ctx.act, ctx, ctx.topic_title(ctx.act.topics[0]) if ctx.act.topics else "this", random.Random(ctx.act.act_id))
        meta = {"usage": res.get("usage", {})}
        if filled:
            meta["filled_slots"] = filled
        return Rendered(subject=subject, body=body, writer=self.name, meta=meta)
