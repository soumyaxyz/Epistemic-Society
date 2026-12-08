"""Actor-specific observation of world conditions (engine v14, `world_conditions`).

W(t) reaches people in two ways: through the news (visibility-controlled events, channels/background.py) and by
direct observation, which this module adds. Its source is W(t) itself: sim.world.conditions holds every sourced
series of the world (scenario/timeline.py: kind, place, topics, source, daily values), and the dated events
derived from a series carry its id (`series`). Who observes a series follows from what the series is:

  weather  a person whose city is the series' place experiences its anomalies (a heat wave, a snowfall): they
           acquire the event claim by perception on the day (at the event's time), whether or not they read the news
  market   a person whose work uses the series (their concerns include its topics: a gas trader, a risk analyst)
           sees the settled price on their work feed: they acquire the event claim at its release if at work,
           otherwise at their next moment at work

An observation is evidence in H_i like any other acquisition (mode perception, channel `observation`). It forces
nothing: whether a person acts on it follows from impact and their duties as for any acquired event. A person
without a declared city observes no local weather (not defined = not modeled).
"""

from __future__ import annotations

from simulator.engine.priority import clip

# [E3] a person's work uses a market series when the series' topics carry at least this share of their concerns
# (concern_overlap, the same measure that gates coordination intents in life.py)
MARKET_CONCERN = 0.3


def city_of(place) -> str:
    return str(place or "").split(",")[0].split("(")[0].strip()


def observers(sim, cond: dict) -> list[str]:
    """The people who observe series `cond` of W(t) directly."""
    humans = [a for a, p in sorted(sim.profiles.items()) if sim.actor_types.get(a, "human") == "human"]
    if cond.get("kind") == "weather":
        city = city_of(cond.get("place"))
        return [a for a in humans if city and sim.profiles[a].city and city_of(sim.profiles[a].city) == city]
    topics = tuple(cond.get("topics") or ())
    return [a for a in humans if topics and clip(sim.profiles[a].concern_overlap(topics)) >= MARKET_CONCERN]


def install(sim, events: list[dict], times: dict[str, float]) -> dict:
    """events: imported timeline events; times: event id -> release time (sim minutes). Observation is planned
    from the series in W(t) (sim.world.conditions) that each event derives from."""
    from simulator.institutions import work as W
    conditions = getattr(sim.world, "conditions", None) or {}
    who_by_series = {sid: observers(sim, c) for sid, c in conditions.items()}
    plan = {"weather": 0, "market": 0}
    for ev in events:
        sid, t = ev.get("series"), times.get(ev["id"])
        cids = [c["id"] for c in ev.get("claims") or []]
        if sid not in conditions or t is None or not cids:
            continue
        kind = conditions[sid].get("kind")
        for a in who_by_series[sid]:
            at = t
            if kind == "market" and sim.profiles[a].schedule.mode(sim.calendar, t) != "working":
                at = W.next_working(sim, a, t)
            if at is None:
                continue
            sim.at(at, lambda a=a, ev=ev, cids=cids: _observe(sim, a, ev, cids))
            plan[kind if kind in plan else "market"] += 1
    sim.__dict__["observation_plan"] = plan
    return plan


def _observe(sim, a: str, ev: dict, cids: list[str]) -> None:
    t = sim.env.now
    for cid in cids:
        if cid in sim.world.claims and not sim.ledger.knows(a, cid, t):
            sim.acquire(a, cid, t, source_event=f"{ev['id']}.observed", mode="perception", channel="observation",
                        parents=(sim._wnode(cid),))
