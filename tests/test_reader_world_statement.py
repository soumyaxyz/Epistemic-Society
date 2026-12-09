"""LLM reader keeps only world statements among its extra facts (no network)."""

from __future__ import annotations

from simulator.slots.reader import world_statement

DROP = ["Can you let me know?", "Talk soon", "Let me know if you have any questions",
        "The email is a forwarded message", "The email is about regulatory matters.",
        "Peter is the sender of the email", "The sender is checking in with the recipient.",
        "This message asks for the Q3 numbers", "The subject is urgent."]
KEEP = ["Nelson is gradually increasing his mileage", "The meeting is scheduled for Monday, August 13 at 9:00 AM",
        "Key metrics are in line with projections.", "There is a tropical storm impacting production and operations",
        "The sender will follow up with the August 10 report shortly",
        "Corey Woodruff will follow up with the August 10 report shortly"]


def test_world_statement_filter():
    assert [t for t in DROP if world_statement(t)] == []
    assert [t for t in KEEP if not world_statement(t)] == []


def test_reader_drops_non_world_statements_and_logs_them():
    from simulator.channels.email import Message
    from simulator.slots.reader import LLMReader

    def chat(url, model, prompt, max_tokens, seed, **kw):
        return {"text": '{"speech_act": "inform", "stated": [], "other_facts": ["The email is a quick update", '
                        '"Talk soon", "The Denver lease was renewed for five years"]}'}
    r = LLMReader("http://fake", chat=chat)

    class View:
        agent_id = "bob"
    r.candidates = lambda message, view: []
    msg = Message("m1", "a1", "alice", ("bob",), (), "Hi", "Body", 0.0, "t1")
    res = r.read(msg, View())
    assert [x for _a, x in res.other] == ["The Denver lease was renewed for five years"]
    assert r.calls[-1]["other_facts_not_world"] == ["The email is a quick update", "Talk soon"]
