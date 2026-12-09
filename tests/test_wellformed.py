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


def _run(chat, gate=True):
    w = LLMWriter("http://stub", chat=chat)
    res = build(load_spec(FIX / "dmv.yaml"), seed=1, days=3, writer=w)
    res.sim.wellformed_gate = gate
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


def test_engine_regenerates_a_draft_with_slots():
    sim = _run(slot_chat).sim
    llm_acts = [x for x in sim.audit_log if any(at["writer"] != sim.certified_writer.name for at in x["attempts"])]
    assert llm_acts
    assert all("slot" in at.get("malformed", ()) for x in llm_acts for at in x["attempts"] if at["attempt"] != "fallback")
    assert not any("[Name]" in m.body for m in sim.messages.values())


def hardbreak_chat(url, model, prompt, max_tokens, seed, *a, **k):
    facts = [ln[2:] for ln in prompt.splitlines() if ln.startswith("- ")]
    return {"text": "Hi,  \n" + "  \n".join(facts) + "  \nThanks  "}


def test_llm_writer_drops_markdown_hard_breaks():
    sim = _run(hardbreak_chat).sim
    llm = [m for m in sim.messages.values() if m.writer == "llm"]
    assert llm
    assert not any(" \n" in m.body.split("----- Original message -----")[0] for m in llm)
