import random

from calibration.packetize import Packet
from simulator.evaluation.oracle_controls import (
    TEMPLATE,
    _destroy_threads,
    _perturb_recipients,
    _perturb_timestamps,
    _split_by_sender,
    _template,
)


def _pk(sender: str, k: int) -> Packet:
    return Packet(
        packet_id=f"mailbox:enron:{sender}:m{k}",
        unit="mailbox",
        texts=(f"body {sender} {k} a", f"body {sender} {k} b"),
        recipients=((f"r{k}",), (f"r{k}", "x")),
        timestamps=("2001-01-01T00:00:00", f"2001-01-0{k % 9 + 1}T12:00:00"),
    )


PACKETS = [_pk(s, k) for s in ("s1", "s2", "s3", "s4") for k in range(3)]


def test_sender_split_is_identity_disjoint():
    a, b = _split_by_sender(PACKETS, random.Random(0))
    assert a and b
    assert not ({p.packet_id.split(":")[2] for p in a} & {p.packet_id.split(":")[2] for p in b})


def test_perturbations_preserve_shape_and_change_only_their_field():
    rng = random.Random(0)
    for p, q in zip(PACKETS, _perturb_timestamps(PACKETS, rng)):
        assert q.texts == p.texts and q.recipients == p.recipients and len(q.timestamps) == len(p.timestamps)
    for p, q in zip(PACKETS, _perturb_recipients(PACKETS, rng)):
        assert q.texts == p.texts and q.timestamps == p.timestamps and len(q.recipients) == len(p.recipients)
    assert all(set(q.texts) == {TEMPLATE} for q in _template(PACKETS))


def test_destroyed_threads_draw_only_from_other_groups():
    groups = [Packet(f"group:enron:g{i}", "group", (f"t{i}a", f"t{i}b"), (("r",), ("r",)), (None, None)) for i in range(5)]
    for g, d in zip(groups, _destroy_threads(groups, random.Random(0))):
        assert d.n_messages == g.n_messages
        assert not (set(d.texts) & set(g.texts))
