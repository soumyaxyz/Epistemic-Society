"""simulator/society/keeping.py: what a mailbox still holds at collection."""
from collections import Counter
from types import SimpleNamespace

from simulator.channels.email import Mailbox
from simulator.society import keeping as KP

DAY = KP.DAY


def _sim(year=2001, n=600, read=True, answered=False):
    box = Mailbox("a")
    msgs, acts = {}, {}
    for i in range(n):
        e = box.add(f"m{i}", "inbox", i * 10.0)
        if read:
            e.read_at = i * 10.0 + 5
        msgs[f"m{i}"] = SimpleNamespace(message_id=f"m{i}", act_id=f"act{i}")
        acts[f"act{i}"] = SimpleNamespace(in_reply_to=None, forward_of=None, sender="b", t=i * 10.0)
        if answered:
            acts[f"r{i}"] = SimpleNamespace(in_reply_to=f"act{i}", forward_of=None, sender="a", t=i * 10.0 + 6)
    box.add("s0", "sent", 3.0)
    return SimpleNamespace(mailboxes={"a": box}, messages=msgs, acts=acts, era_year=year)


def _share(sim, lag, seed=1):
    k = KP.kept(sim, ["a"], seed=seed, start=0.0, end=30 * DAY, lag_days=lag)
    return sum(1 for m in sim.messages if "a" in k.get(m, [])) / len(sim.messages), k


def test_dispositions_follow_dabbish_2005():
    c = Counter(KP.disposition(3, "a", f"m{i}", "answered") for i in range(20000))
    assert abs(c["file"] / 20000 - 0.29) < 0.015 and abs(c["delete"] / 20000 - 0.15) < 0.015
    assert KP.disposition(3, "a", "m1", "unread") == "leave"


def test_sent_mail_always_kept_and_deterministic():
    sim = _sim()
    s1, k1 = _share(sim, 240)
    s2, k2 = _share(sim, 240)
    assert k1 == k2 and "a" in k1["s0"]


def test_purge_cycle_keeps_only_filed_mail_long_after():
    s, _ = _share(_sim(answered=True), lag=240)
    assert abs(s - 0.29) < 0.05  # filed share of answered mail
    s, _ = _share(_sim(), lag=240)
    assert abs(s - 0.28) < 0.05


def test_no_purge_after_2002_keeps_inbox_mail():
    s, _ = _share(_sim(year=2026, answered=True), lag=240)
    assert abs(s - 0.85) < 0.05  # everything but the deleted share


def test_at_collection_time_recent_mail_is_all_there():
    s, _ = _share(_sim(answered=True), lag=0)
    assert s > 0.95  # deleted items not yet emptied, inbox not yet purged
