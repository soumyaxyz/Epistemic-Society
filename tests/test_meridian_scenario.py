"""meridian_2001: the Enron-shaped fictional scenario (high- and low-fidelity cast, lists, broadcasts)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from simulator.scenario.loader import fidelity_of, load_spec
from simulator.scenario.schema import all_agent_entries
from simulator.scenario.validator import validate

ROOT = Path(__file__).resolve().parents[1]
MER = ROOT / "simulator/scenario/scenarios/meridian_2001_staffed.yaml"


@pytest.fixture(scope="module")
def spec():
    return load_spec(MER)


def test_validates_and_has_the_enron_shape(spec):
    assert validate(spec) == []
    entries = all_agent_entries(spec)
    fid = [fidelity_of(a, g) for a, g in entries]
    tracked = [a for a, _ in entries if a.get("tracked")]
    assert len(tracked) == 50
    assert 10 * len(tracked) <= fid.count("low") <= 100 * len(tracked) and fid.count("list") >= 10 and fid.count("automated") >= 3
    assert all(fidelity_of(a, g) == "high" for a, g in entries if a.get("tracked"))
    assert spec["setting"]["observe"] == "tracked"
    assert spec["setting"]["auto_relationships"]["reciprocal"] is False
    assert any(ev.get("promote") for ev in spec["timeline"])


def test_tracked_network_is_sparse_and_partly_one_way(spec):
    tracked = {a["id"] for a in spec["agents"]}
    edges = {(a["id"], r["to"]) for a in spec["agents"] for r in a.get("relationships", []) if r["to"] in tracked}
    assert 0 < len(edges) < 0.05 * len(tracked) * (len(tracked) - 1)
    mutual = sum(1 for (x, y) in edges if (y, x) in edges)
    assert mutual < len(edges)


def test_no_real_enron_names(spec):
    names = {a.get("name", "").lower() for a, _ in all_agent_entries(spec)}
    famous = {"kenneth lay", "jeffrey skilling", "jeff skilling", "andrew fastow", "sherron watkins",
              "louise kitchen", "john lavorato", "vince kaminski", "greg whalley"}
    assert not names & famous
    cust = ROOT / "calibration/processed/enron_custodians.json"
    if not cust.exists():
        pytest.skip("Enron custodian list not available locally")
    pairs = {f"{a}.{b}" for a, b in re.findall(r"([a-z]+)\.([a-z]+)@enron\.com", cust.read_text().lower())}
    surnames = {p.split(".")[1] for p in pairs}
    for n in names:
        parts = n.split()
        if len(parts) == 2:
            assert f"{parts[0]}.{parts[1]}" not in pairs, n
            assert parts[1] not in surnames, n
    roles = ROOT / "calibration/processed/enron_roles.json"
    if roles.exists():
        locs = {f"{a}.{b}" for a, b in re.findall(r"([a-z]+)\.([a-z]+)@enron\.com", roles.read_text().lower())}
        assert not {n.replace(" ", ".") for n in names} & locs


def test_builder_is_deterministic(tmp_path):
    from simulator.scenario.builders.meridian_2001 import build
    a, b = build(k=12, seed=3, n_internal_per_dept=5), build(k=12, seed=3, n_internal_per_dept=5)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert validate(a) == []
