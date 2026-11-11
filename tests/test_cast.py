"""D12 (cast template: N and M emerge from the roles around the tracked people) and D13 (active windows, bounces)."""

import json
from datetime import date, timedelta
from pathlib import Path

from simulator.scenario.builders.org_world import build_world, check_brief, default_cast, population_report
from simulator.scenario.loader import build
from simulator.scenario.validator import validate

BRIEF = Path(__file__).resolve().parents[1] / "simulator/scenario/briefs/meridian_2001.json"


def cast_world(k=12):
    b = json.loads(BRIEF.read_text())
    b["cast"] = default_cast(b)
    assert check_brief(b) == []
    return build_world(b, k=k, seed=0)


def test_population_emerges_from_cast():
    spec = cast_world()
    assert validate(spec) == []
    rep = population_report(spec)
    assert rep["K"] == 12
    # no fixed pools: M scales with K instead of internal_per_dept x departments plus whole outside staffs
    assert rep["M"] < 60 * rep["K"]
    assert "close colleague" in rep["roles"]["high"]
    big = population_report(cast_world(k=36))
    assert big["M"] > rep["M"]


def test_bounce_outside_active_window():
    spec = cast_world()
    ag = {a["id"]: a for g in spec["groups"] for a in g["members"] if isinstance(a, dict) and "id" in a}
    late = date.fromisoformat(str(spec["setting"]["start"])) + timedelta(days=60)
    for a in spec["agents"]:  # every untracked colleague joins after the run: mail to them bounces
        for r in a.get("relationships", []):
            if ag.get(r["to"], {}).get("cast_role") == "close colleague":
                ag[r["to"]]["active_from"] = str(late)
    res = build(spec, seed=0, days=6)
    sim = res.sim
    sim.run(res.end)
    gone = {x for x, a in ag.items() if a.get("active_from")}
    assert all(not sim.is_active(x) for x in gone)
    assert sim.bounces  # mail that bypasses the address book (Cc, managers, counterparts) still goes out
    notices = [m for m in sim.messages.values() if m.sender.startswith("mailer_daemon_")]
    assert notices and all(sim.mailboxes[m.to[0]].entry(m.message_id, "inbox") for m in notices)
    for b in sim.bounces:
        assert b["recipient"] in gone and b["reason"] == "address not found"
        assert not sim.mailboxes[b["recipient"]].entry(b["message_id"], "inbox")
