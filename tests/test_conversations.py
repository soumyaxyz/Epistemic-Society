"""The one conversation-reconstruction rule (simulator/evaluation/conversations.py)."""
from simulator.evaluation.conversations import DAY, reconstruct, validate


def row(t, sender, to, status="new", subj="s", cc=(), run="r", chain=None):
    return {"t": t * 3600.0, "sender": sender, "to": list(to), "cc": list(cc), "status": status, "subj": subj, "run": run,
            "chain": chain}


def test_unprefixed_mail_opens_a_new_conversation_each_time():
    rows = [row(0, "a", ["b"]), row(1, "a", ["b"]), row(2, "b", ["a"], "reply")]
    c = reconstruct(rows)
    assert c[0] != c[1] and c[2] == c[1]  # the reply joins the most recent one


def test_reply_needs_a_shared_participant_and_the_window():
    rows = [row(0, "a", ["b"]), row(1, "x", ["y"], "reply"), row(2 + 15 * 24, "b", ["a"], "reply")]
    c = reconstruct(rows, window_s=14 * DAY)
    assert len(set(c)) == 3
    assert reconstruct(rows[::2], window_s=None)[0] == reconstruct(rows[::2], window_s=None)[1]


def test_ranked_match_prefers_the_conversation_the_reply_is_addressed_into():
    # a and b both sent the same subject to c; c answers a, later than b's mail
    rows = [row(0, "a", ["c"]), row(1, "b", ["c"]), row(2, "c", ["a"], "reply")]
    c = reconstruct(rows)
    assert c[2] == c[0]
    assert reconstruct(rows, overlap="sender")[2] == c[1]  # the unranked rule takes the most recent


def test_reply_to_a_list_broadcast_joins_it_and_a_forward_needs_the_forwarder():
    rows = [row(0, "hr", ["list_all"]), row(1, "m", ["hr"], "reply"), row(2, "z", ["hr"], "forward")]
    c = reconstruct(rows)
    assert c[1] == c[0] and c[2] != c[0]


def test_runs_and_subjects_never_mix_and_order_is_preserved():
    rows = [row(1, "b", ["a"], "reply"), row(0, "a", ["b"]), row(2, "b", ["a"], "reply", run="q"),
            row(3, "b", ["a"], "reply", subj="other")]
    c = reconstruct(rows)
    assert c[0] == c[1] and len({c[1], c[2], c[3]}) == 3


def test_validate_scores_against_true_chains():
    rows = [row(0, "a", ["b"], chain=1), row(1, "b", ["a"], "reply", chain=1), row(2, "a", ["b"], chain=2)]
    v = validate(rows, reconstruct(rows))
    assert v["pair_f1"] == 1.0 and v["reconstructed"]["conversations"] == 2
    assert validate(rows, ["x"] * 3)["pair_precision"] < 1.0
