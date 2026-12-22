"""Well-formedness gate (simulator/epistemics/wellformed.py and Simulation.wellformed_check)."""

from __future__ import annotations

from pathlib import Path

from simulator.epistemics import wellformed as WF
from simulator.scenario.loader import build, load_spec
from simulator.slots.writer import LLMWriter
from simulator.tracking.corpus import compute_stats

FIX = Path(__file__).resolve().parent / "fixtures"

SOUP = ("IntermediateSimulator 'DisconnectedRoutes resolveAuthenticator getHandleState 盆 internet "
        "ProtoBufferX _cfgLoad mergeTokens WidgetFactoryImpl onClickListener")


def test_token_soup_fails_on_word_shape():
    r = WF.check(SOUP)
    assert not r["ok"] and "word_shape" in r["reasons"] and r["word_shape"] < WF.MIN_WORD_SHAPE


def test_ordinary_mail_passes():
    for text in ("Thanks, will do.",
                 "10:30 works for me. See you then -- Jeff",
                 "Jeff,\nFERC's order on the CA ISO tariff came out today. Can you call me at 713-853-1234 "
                 "re: the Q3 numbers? Mtg moved to 3pm.\nThx, Sara",
                 "See http://www.example.com/corp/releases/2001/docs/12345-a-rather-long-path-name.html "
                 "or write to kim.watson@example.com",
                 "Agenda: 1) budget, 2) staffing, 3) the follow-up on Q4. $1.2m approved; 15% over plan.",
                 "...",
                 ""):
        assert WF.check(text)["ok"], (text, WF.check(text))


def test_world_names_pass_as_written():
    names = WF.name_tokens(["Ana McAllister", "DeShawn Okafor", "Doña Pérez"])
    text = "Ana McAllister and DeShawn Okafor met Doña Pérez about the contract on Friday afternoon."
    assert WF.check(text, names)["ok"]
    assert WF.word_shaped("McAllister", names) and not WF.word_shaped("McAllister")


def test_foreign_script_long_runs_and_loops_fail():
    assert "script" in WF.check("Meeting moved to 会议室 tomorrow at noon.")["reasons"]
    assert "long_run" in WF.check("Status: " + "x" * WF.MAX_RUN + " done")["reasons"]
    assert "loop" in WF.check("please " * WF.MAX_REPEAT + "confirm")["reasons"]
    assert "loop" in WF.check(" ".join(["the meeting is at noon"] * 8))["reasons"]
    assert WF.check("We met Tuesday to go over the plan. The plan is fine, but the budget for the plan needs "
                    "work before Friday, and the plan owner should sign off.")["ok"]


def test_short_text_is_not_judged_on_the_ratio():
    assert WF.check("resolveAuthenticator getHandleState")["ok"]  # under MIN_TOKENS


class TextConveyance:
    """A stand-in conveyance reader: a claim is conveyed when its text appears in the email."""
    def conveys(self, subject, body, act_id, intended, decoys):
        flat = " ".join(body.split()).lower()
        missing = [c for c, text in intended if " ".join(text.split()).lower().rstrip(".") not in flat]
        return {"ok": not missing, "missing": missing}


def _run(chat, gate=True, conveyance=None):
    w = LLMWriter("http://stub", chat=chat)
    res = build(load_spec(FIX / "dmv.yaml"), seed=1, days=3, writer=w)
    res.sim.wellformed_gate = gate
    res.sim.conveyance_reader = conveyance
    res.sim.run(until=res.end)
    return res


def soup_chat(url, model, prompt, max_tokens, seed, *a, **k):
    return {"text": SOUP}


def prose_chat(url, model, prompt, max_tokens, seed, *a, **k):
    facts = [ln[2:] for ln in prompt.splitlines() if ln.startswith("- ")]
    return {"text": "Hi,\n" + "\n".join(facts) + "\nThanks"}


def test_engine_falls_back_to_the_template_on_token_soup():
    res = _run(soup_chat)
    sim = res.sim
    llm_acts = [x for x in sim.audit_log if any(at["writer"] != sim.certified_writer.name for at in x["attempts"])]
    assert llm_acts
    for x in llm_acts:
        assert x["outcome"] in ("fallback", "dropped")
        assert all("word_shape" in at.get("malformed", ()) for at in x["attempts"] if at["attempt"] != "fallback")
    assert not any(m.writer == "llm" for m in sim.messages.values())
    assert compute_stats(sim, res)["malformed_attempts"].get("word_shape", 0) >= len(llm_acts)


def test_gate_off_reproduces_the_old_behavior_and_prose_is_untouched():
    off = _run(soup_chat, gate=False)
    assert any(m.writer == "llm" for m in off.sim.messages.values())
    on = _run(prose_chat)
    assert not any("malformed" in at for x in on.sim.audit_log for at in x["attempts"])


BIRTHDAY = ("Hope you had a great birthday weekend with the family. We missed you at the Friday lunch, but Sam "
            "says the cake was worth staying home for. Let me know when you are free next week to catch up on "
            "the budget review and the new hire plan.")


def test_whole_body_written_twice_fails_as_a_loop():
    r = WF.check(BIRTHDAY + "\n\n" + BIRTHDAY)
    assert "loop" in r["reasons"], r
    assert WF.check(BIRTHDAY)["ok"]


def test_headers_separators_and_dotted_lines_are_not_long_runs():
    for text in ("From: Molly Magee      12/06/2000 04:51 PM\nTo: Christiaan Huizer@ENRON_DEVELOPMENT\n"
                 "cc: Kim Watson/HOU/ECT@ECT\nSubject: Re: offsite\n\nSee you there.",
                 "Thanks.\n" + "-" * 70 + "\nSent from the road",
                 "--\nMultiple messages in MIME format; see the link "
                 "http://www.example.com/a/very/long/path/to/some_resource_name_that_goes_on_and_on.html",
                 "Weekly.school.of.data.science.report.is.done.(Luke.Pittman)",
                 "Ref: DOC_ID=AB12CD34EF56GH78IJ90KL12MN34OP56QR78ST90UV12WX34"):
        r = WF.check(text)
        assert "long_run" not in r["reasons"], (text, r)
    assert WF.longest_letter_run("resolveAuthenticatorHandleState") == len("Authenticator")


def test_lists_are_not_judged_as_loops():
    agenda = "\n".join(["Agenda for Thursday:"] + [f"{i}. IT Infrastructure update and next steps" for i in range(1, 6)]
                       + [f"[{i}] IT Infrastructure update and next steps" for i in range(1, 6)]
                       + [f"({i}) IT Infrastructure update and next steps" for i in range(1, 6)]
                       + ["- IT Infrastructure update and next steps"] * 4 + ["Please send comments by noon."])
    r = WF.check(agenda)
    assert r["ok"], r


def test_unfilled_template_slots_fail():
    for body in ("Hi [Name],\nThe report is ready.\nBest,\n[Your Name]",
                 "Call me at [Phone Number] about the audit.",
                 "Send it to [EMAIL] by Friday.", "The account [REDACTED] is closed.",
                 "Thanks,\nPeter\n[Contact Information]"):
        r = WF.check(body)
        assert "slot" in r["reasons"], body
        assert r["slots"]
    for body in ("See item [1] and [a] below.", "The memo [attached] covers it.", "Thanks [again] for the help.",
                 "The FERC order [draft] is final.", BIRTHDAY):
        assert WF.check(body)["ok"], body


def slot_chat(url, model, prompt, max_tokens, seed, *a, **k):
    facts = [ln[2:] for ln in prompt.splitlines() if ln.startswith("- ")]
    return {"text": "Hi [Name],\n" + "\n".join(facts) + "\nBest,\n[Your Name]"}


def test_name_slots_are_filled_with_the_exchange_names():
    """[Name] / [Your Name] are filled with the names the writer was given (identity, never a fact): the draft
    commits as written by the model, with no rejection and no fallback."""
    sim = _run(slot_chat).sim
    llm = [m for m in sim.messages.values() if m.writer == "llm"]
    assert llm
    assert not any("[Name]" in m.body or "[Your Name]" in m.body for m in sim.messages.values())
    for m in llm[:20]:
        assert sim.names[m.sender] in m.body
    assert all(x["outcome"] == "committed" for x in sim.audit_log
               if any(at["writer"] == "llm" for at in x["attempts"]))


def value_slot_chat(url, model, prompt, max_tokens, seed, *a, **k):
    facts = [ln[2:] for ln in prompt.splitlines() if ln.startswith("- ")]
    return {"text": "Hi,\n" + "\n".join(facts) + "\nCall me at [Phone Number] if needed.\nThanks"}


def test_a_value_slot_line_is_struck_not_guessed():
    """A value slot ([Phone Number]) is never guessed: its line is struck (deletion only), every gate runs again,
    the repaired draft still conveys every intended claim (conveyance reader), and the model's draft commits."""
    sim = _run(value_slot_chat, conveyance=TextConveyance()).sim
    llm_acts = [x for x in sim.audit_log if any(at["writer"] == "llm" for at in x["attempts"])]
    assert llm_acts
    assert all(x["outcome"] == "committed" for x in llm_acts)
    assert all("repair" in x["attempts"][-1] and x["attempts"][-1]["ok"] and x["attempts"][-1]["conveys"] is not False
               for x in llm_acts)
    assert not any("[Phone Number]" in m.body or "Call me at" in m.body for m in sim.messages.values())


def test_fallback_keeps_the_senders_voice_and_form():
    """A fallback (here: token soup on every attempt) is the certified template written in the sender's own
    voice and the email's form draw, the same draw the LLM writer was given."""
    from simulator.slots.writer import email_form
    res = _run(soup_chat)
    sim = res.sim
    fb = [x for x in sim.audit_log if x["outcome"] == "fallback"]
    assert fb
    assert all(x["attempts"][-1]["attempt"] == "fallback" and x["attempts"][-1]["voiced"] for x in fb)
    by_act = {m.act_id: m for m in sim.messages.values()}
    checked = 0
    for x in fb[:30]:
        act = sim.acts[x["act_id"]]
        m = by_act.get(act.act_id)
        if m is None or act.forward_of is not None:
            continue
        ctx = sim._render_context(act, 0, sim._message_of(act.in_reply_to), None, writer=sim.certified_writer)
        form = email_form(ctx)
        own = m.body.split("\n-----")[0].strip().splitlines()
        head = own[0].strip() if own else ""
        if form["greet"]:  # a greeting line: short, ends like a salutation
            assert len(head.split()) <= 4 and head[-1:] in ",-", (form, own[:2])
        else:
            assert not GREETING_LINE.match(head), (form, own[:2])
        checked += 1
    assert checked >= 5


GREETING_LINE = __import__("re").compile(r"^(hi|hello|hey|dear|morning|good morning)[^.!?]{0,30}[,-]?$", 2)


def _first_word(line: str) -> str:
    w = line.split()[0] if line.split() else ""
    return w.rstrip(",-")


def test_repair_strikes_only_flagged_lines_and_never_a_missing_claim():
    from simulator.slots.writer import Rendered
    sim = _run(prose_chat).sim
    r = Rendered(subject="s", body="Hi,\nThe audit is done.\nThe merger closed.\n\n----- Original message -----\n> q\n",
                 writer="llm")
    fixed = sim.repair(r, {"ok": False, "sendtime_ok": False, "sendtime_flagged": ["The merger closed."]})
    assert fixed is not None and "merger" not in fixed.body and "The audit is done." in fixed.body
    assert "> q" in fixed.body and fixed.meta["repair"]["struck_lines"] == 1
    assert sim.repair(r, {"ok": False, "conveys": False, "sendtime_flagged": ["The merger closed."]}) is None
    assert sim.repair(r, {"ok": False, "malformed": ["word_shape"]}) is None
    assert sim.repair(r, {"ok": False, "empty": True}) is None
    only = Rendered(subject="s", body="The merger closed.\n", writer="llm")
    assert sim.repair(only, {"ok": False, "sendtime_flagged": ["The merger closed."]}) is None
    # a repaired draft commits only if it conveys every intended claim: the conveyance reader's verdict, else
    # every claim found in the text -- a claim the draft already lacked is not excused
    from types import SimpleNamespace
    base_text = sim.claim_text
    sim.claim_text = lambda c: "The Denver office lease was renewed for five years" if c == "FX" else base_text(c)
    act = SimpleNamespace(claims=("FX",))
    says = Rendered(subject="s", body="Hi,\nThe Denver office lease was renewed for five years.\nThanks\n", writer="llm")
    paraphrase = Rendered(subject="s", body="Hi,\nGood news: Denver office lease renewed, five years.\n", writer="llm")
    lacks = Rendered(subject="s", body="Hi,\nThanks\n", writer="llm")
    assert sim._repair_conveys(act, paraphrase, {})
    assert sim._repair_conveys(act, says, {}) and not sim._repair_conveys(act, lacks, {})
    assert sim._repair_conveys(act, lacks, {"conveys": True}) is True
    assert not sim._repair_conveys(act, says, {"conveys": False})


def test_typography_is_the_mediums_convention_on_own_text_only():
    from simulator.channels.typography import typeset_own
    body = 'He said "it\'s fine" -- see you...\n\n----- Original message -----\n> "quoted" -- text...\n'
    curly = typeset_own(body, {"quotes": "curly", "dashes": "unicode", "ellipsis": "unicode"})
    own, quoted = curly.split("-----", 1)
    assert "“it’s fine”" in own and "—" in own and "…" in own
    assert '> "quoted" -- text...' in quoted
    back = typeset_own(curly, {"quotes": "ascii", "dashes": "ascii", "ellipsis": "ascii"})
    assert back.split("-----", 1)[0] == body.split("-----", 1)[0].replace(" -- ", "--")
    assert typeset_own(body, None) == body and typeset_own(body, {"quotes": "as_written"}) == body
    import pytest
    with pytest.raises(ValueError):
        typeset_own(body, {"quotes": "fancy"})


def hardbreak_chat(url, model, prompt, max_tokens, seed, *a, **k):
    facts = [ln[2:] for ln in prompt.splitlines() if ln.startswith("- ")]
    return {"text": "Hi,  \n" + "  \n".join(facts) + "  \nThanks  "}


def test_llm_writer_drops_markdown_hard_breaks():
    sim = _run(hardbreak_chat).sim
    llm = [m for m in sim.messages.values() if m.writer == "llm"]
    assert llm
    assert not any(" \n" in m.body.split("----- Original message -----")[0] for m in llm)


def test_template_never_pads_toward_a_length():
    """Length follows content: no content-free filler sentence ever appears in template mail."""
    from simulator.slots.writer import PHRASE_BANKS
    sim = _run(soup_chat).sim
    fillers = set(PHRASE_BANKS["closer"]) | set(PHRASE_BANKS["social_line"])
    tm = [m for m in sim.messages.values() if m.writer == "template"]
    assert tm
    assert not any(f in m.body.split("\n-----")[0] for m in tm for f in fillers)


def test_length_preference_is_conditional_on_content_and_verbosity():
    from types import SimpleNamespace
    from simulator.slots.writer import email_form, form_text

    def ctx(n_words, verbosity, act_words=None):
        act = SimpleNamespace(sender="a", act_id="x1", forward_of=None, speech_act="inform", claims=("c",),
                              refs=(), task=None)
        return SimpleNamespace(voice={"verbosity": verbosity, "greeting": 0.5, "signoff": 0.5, "questions": 1.0},
                               voice_params={"form": {"act_words": act_words or {}}}, act=act, run_seed=1,
                               claim_text={"c": " ".join(["w"] * n_words)})
    assert email_form(ctx(10, 1.0))["words"] == 10
    assert email_form(ctx(20, 1.0))["words"] == 20
    assert email_form(ctx(10, 2.0))["words"] == 20
    assert email_form(ctx(10, 1.0, {"inform": 6}))["words"] == 16
    text = form_text(email_form(ctx(10, 0.5)))
    assert "about 5 words" in text and "Use fewer if the content needs fewer" in text and "never add" in text


def filler_chat(url, model, prompt, max_tokens, seed, *a, **k):
    facts = [ln[2:] for ln in prompt.splitlines() if ln.startswith("- ")]
    return {"text": "Hi,\nGotcha. " + " ".join(facts) + "\nNoted.\nThanks"}


def test_standalone_filler_is_struck_and_every_gate_runs_again():
    """H12: stand-alone acknowledgement filler ("Gotcha.", "Noted.") in a model draft is struck by deletion-only
    repair; the repaired draft passes every gate, conveys the act's claims, and keeps the closing "Thanks"."""
    from simulator.slots.writer import filler_sentences
    sim = _run(filler_chat, conveyance=TextConveyance()).sim
    llm = [m for m in sim.messages.values() if m.writer == "llm"]
    assert llm
    for m in llm:
        own = m.body.split("\n-----")[0]
        act = sim.acts[m.act_id]
        assert not filler_sentences(own, act.speech_act), own
        assert "Noted." not in own and "Thanks" in own
        if act.speech_act not in ("accept", "acknowledge", "decline", "social"):
            assert "Gotcha." not in own  # a reply act may keep its first acknowledgement as the reply itself
    repaired = [x for x in sim.audit_log if any(at.get("repair") for at in x["attempts"])]
    assert repaired and all(x["outcome"] == "committed" for x in repaired)


def test_filler_detection_keeps_content_and_the_reply_itself():
    from simulator.slots.writer import filler_sentences as F
    assert F("Gotcha. On it. The audit moved to Friday.", "inform") == ["Gotcha.", "On it."]
    assert F("Sounds good.", "accept") == []  # the reply itself
    assert F("Noted, thanks. Will do.", "acknowledge") == ["Will do."]
    assert F("Good! The merger closed.\nThanks,", "inform") == ["Good!"]
    assert F("Hi Bob,\nThe deal is fine by me.\nBest,", "inform") == []
    assert F("Thanks,\nAlice", "inform") == []  # a closing thanks is a sign-off, not filler


def test_regeneration_names_the_claims_an_earlier_draft_did_not_convey():
    """Fallback (item 2): when the conveyance reader finds an intended claim missing, the next attempt's prompt
    names it, as the send-time path names flagged statements."""
    prompts = []

    def vague(url, model, prompt, max_tokens, seed, *a, **k):
        prompts.append(prompt)
        facts = [ln[2:] for ln in prompt.split("An earlier draft")[-1].splitlines() if ln.startswith("- ")] \
            if "An earlier draft" in prompt else []
        return {"text": "Hi,\n" + (" ".join(facts) if facts else "Some news on that front.") + "\nThanks"}
    sim = _run(vague, conveyance=TextConveyance()).sim
    stressed = [p for p in prompts if "An earlier draft did not clearly convey these facts" in p]
    assert stressed
    acts = [x for x in sim.audit_log if any(at.get("conveys") is False for at in x["attempts"])]
    assert acts and any(x["outcome"] == "committed" for x in acts)  # the named claims are then conveyed
