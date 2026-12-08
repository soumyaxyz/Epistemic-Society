"""Goals G_i (engine v14, `goals`): what a person is currently trying to get done.

G_i is read from the person's own state only: their open obligations C_i (process tasks, requests they accepted,
action items, event responses) and their placement in an institution (position, the processes they own). It
never reads hidden world state or another person's state (noninterference).

Consumers
  life._pick_topic   a spontaneous message (question, FYI, social aside) is about the person's concerns or about
                     what their open obligations are about, the two weighted equally [E3]
  writer context     current work and the obligation behind an act (simulation._render_context)
"""

from __future__ import annotations

WORK_KINDS = ("task", "request", "question")


def open_work(rt, t: float) -> list:
    """The person's open obligations of a work kind, most pressing first (deadline, then weight)."""
    out = [c for c in rt.sim.commitments.C(rt.id, t) if c.kind in WORK_KINDS and c.resolved_at is None]
    out.sort(key=lambda c: (c.deadline if c.deadline is not None else float("inf"), -c.weight))
    return out


def goal_topics(rt, t: float) -> dict[str, float]:
    """Topic -> summed weight of the open obligations about it."""
    w: dict[str, float] = {}
    for c in open_work(rt, t):
        for tp in c.topics:
            w[tp] = w.get(tp, 0.0) + float(c.weight)
    return w


def current_work(sim, agent: str, t: float, k: int = 2) -> list[str]:
    """Short descriptions of what the person is working on now (their own obligations), for the writer."""
    rt = sim.runtimes.get(agent)
    if rt is None:
        return []
    out = []
    for c in open_work(rt, t)[:k]:
        d = (c.description or "").strip()
        if d and not d.startswith("awaiting"):
            out.append(d)
    return out
