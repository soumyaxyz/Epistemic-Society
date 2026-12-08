"""Every parameter the generic configuration reads from its profiles is registered with an evidence class, and no
registered parameter is class C (docs/evidence/parameters.yaml)."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REG = yaml.safe_load((ROOT / "docs/evidence/parameters.yaml").read_text())
CLASSES = {"A", "B", "E3", "val", "off", "meta", "mechanism"}


def _keys(prof: dict) -> set[str]:
    out = set()
    for k, v in prof.items():
        if k in ("pooled", "moments"):
            out |= {f"{k}.{kk}" for kk in v}
        else:
            out.add(k)
    return out


def test_every_profile_key_registered():
    for name, reg in REG["profiles"].items():
        prof = json.loads((ROOT / f"calibration/profiles/{name}.json").read_text())
        missing = _keys(prof) - set(reg)
        assert not missing, f"{name}: unregistered parameters {sorted(missing)}"


def test_no_class_c_and_known_classes():
    for name, reg in {**REG["profiles"], "engine_v14": REG["engine_v14"]}.items():
        rows = reg.items() if name != "engine_v14" else REG["engine_v14"].items()
        for k, row in rows:
            assert row["class"] in CLASSES, f"{name}.{k}: unknown class {row['class']!r}"
            assert row["class"] != "C", f"{name}.{k}: class C is prohibited"


def test_class_b_names_its_register_row():
    for name, reg in REG["profiles"].items():
        for k, row in reg.items():
            if row["class"] == "B" and k not in ("enron_v10_threads.forward_rate",):
                assert row.get("register") or name == "enron_v10_threads", f"{name}.{k}: class B without register row"
