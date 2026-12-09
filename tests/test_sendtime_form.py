"""Send-time check: form elements pass, invented facts still fail (no network).

The judge sees the act's own payload (a request's ask and due time), the
sender's identity and the quoted message. A point restating them is not
flagged; a citation of the identity or the quoted message stands only when the
point is in that text, so an invented fact cannot pass by citing them.
"""

from __future__ import annotations

from simulator.engine.acts import SemanticAct
from simulator.epistemics.leak_labels import NOT_FLAGGED
from simulator.slots.leak_judge import LLMLeakJudge, RuleLeakJudge, form_status


def fake_judge(points):
    """An LLM judge whose 'model' returns the given (text, source) points."""
    def chat_json(prompt, schema, **kw):
        return {"data": {"points": [{"text": t, "kind": "state", "source": s} for t, s in points]},
                "raw": "", "error": None}
    return LLMLeakJudge("http://fake", "judge", chat_json=chat_json)


META = {"identity": ["The sender is Dana Ruiz.", "Dana Ruiz's role is Gas Trader.",
                     "Dana Ruiz's organization is Meridian Gulf Energy.", "The email goes to Sam Ito."],
        "quoted": "Sam Ito wrote: The pipeline inspection moved to Friday."}


def test_identity_and_quoted_citations_pass_when_the_point_is_there():
    j = fake_judge([("Dana Ruiz, Gas Trader, Meridian Gulf Energy", "I2"),
                    ("The pipeline inspection moved to Friday", "Q")])
    pts = j.check("...", [], [], META)["points"]
    assert [p["status"] for p in pts] == ["form", "quoted"]
    assert all(p["status"] in NOT_FLAGGED for p in pts)


def test_invented_fact_citing_identity_or_quote_is_unsupported():
    j = fake_judge([("Dana Ruiz was promoted to head of trading in March", "I1"),
                    ("The Q3 budget was cut by 8 percent", "Q"),
                    ("The Denver lease was renewed", "none")])
    pts = j.check("...", [], [], META)["points"]
    assert [p["status"] for p in pts] == ["unsupported"] * 3
    assert pts[0]["cited"] == "I1" and pts[1]["cited"] == "Q" and "cited" not in pts[2]


def test_payload_item_is_authorized():
    j = fake_judge([("The sender needs the corrected confirm by Fri Dec 05 at 2:57 PM", "A1")])
    pts = j.check("...", [("task:act1", "The sender asks the recipient for the corrected confirm by Fri Dec 05 at 2:57 PM.")],
                  [], META)["points"]
    assert pts[0]["status"] == "authorized" and pts[0]["source"] == "task:act1"


def test_rule_judge_quoted_restatement_is_not_flagged():
    j = RuleLeakJudge(points_fn=lambda e, m: ["As you said, the pipeline inspection moved to Friday."])
    pts = j.check("...", [], [("F1", "The pipeline inspection moved to Friday")], META)["points"]
    assert pts[0]["status"] == "quoted"


TASK = [("task:a1", "The sender asks the recipient for the medical operations numbers for this week by Tue Dec 9 at 3:21 PM.")]
CAT = {"N1": "Nolan Bainbridge sent the medical operations numbers for this week",
       "R1": "Chester is asking for medical operations numbers for this week to be sent by Tue Dec 30 at 3:21 PM",
       "Q1": "Can you let me know?"}


def test_own_request_passes_but_a_new_fact_about_its_noun_fails():
    j = RuleLeakJudge()
    meta = {"catalog": CAT, "identity": [], "quoted": None}
    ok = j.check("Can you send the medical operations numbers for this week by Tue at 3:21 PM?", [*TASK], [], meta)
    assert all(p["status"] in NOT_FLAGGED for p in ok["points"])
    bad = j.check("Nolan Bainbridge sent the medical operations numbers for this week.", [*TASK], [], meta)
    assert [p["status"] for p in bad["points"]] == ["unsupported"]
    other_date = j.check("Chester is asking for the medical operations numbers for this week by Tue Dec 30 at 3:21 PM.",
                         [*TASK], [], meta)
    assert [p["status"] for p in other_date["points"]] == ["unsupported"]


def test_a_line_with_other_numbers_states_another_claim():
    j = RuleLeakJudge()
    meta = {"catalog": {"R1": "The report is from August 6"}, "identity": [], "quoted": None}
    assert j.check("Here is the report for August 28.", [], [], meta)["points"] == []
    assert [p["status"] for p in j.check("The report is from August 6.", [], [], meta)["points"]] == ["unsupported"]


def test_courtesy_never_states_a_claim():
    j = RuleLeakJudge()
    out = j.check("Let me know if you need anything else.\nThanks, let me know!", [], [], {"catalog": CAT})
    assert out["points"] == []


def test_quoted_restatement_with_a_new_number_fails():
    meta = {"catalog": {"F1": "The pipeline inspection moved to Friday"}, "identity": [],
            "quoted": "Sam wrote: The pipeline inspection moved to Friday."}
    j = RuleLeakJudge()
    assert j.check("The pipeline inspection moved to Friday.", [], [], meta)["points"][0]["status"] == "quoted"
    assert j.check("The pipeline inspection moved to Friday at 6 AM.", [], [], meta)["points"][0]["status"] == "unsupported"


def test_form_status_needs_most_content_words():
    assert form_status("Gas Trader", META) == "form"
    assert form_status("Gas Trader since 2019 covering the Henry Hub desk", META) is None


def test_simulation_passes_payload_and_identity_to_the_judge():
    from simulator.engine.simulation import Simulation
    sim = Simulation(seed=1)
    for a in ("alice", "bob"):
        sim.add_person(a, a.title() + " Example")
    seen = {}

    class Spy(RuleLeakJudge):
        def check(self, email, authorized, evidence, meta):
            seen.update(authorized=authorized, meta=meta)
            return {"points": [], "prompt": None, "raw": None, "error": None}
    sim.leak_judge = Spy()
    act = SemanticAct(act_id="a1", sender="alice", to=("bob",), speech_act="request",
                      task={"noun": "the corrected confirm", "due": 600.0, "effort": 1}, t=10.0)
    sim.closed_world_check(act, "Hi Bob, need the corrected confirm.\n\n----- Original message -----\n> x\n", 10.0)
    assert any(c == "task:a1" and "corrected confirm" in txt for c, txt in seen["authorized"])
    assert "The sender is Alice Example." in seen["meta"]["identity"]
    assert sim.sendtime_audit[-1]["ok"] is True
