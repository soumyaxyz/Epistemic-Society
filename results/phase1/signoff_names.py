"""Wrong sign-off names of the Phase 1 rc1 adapters that match an Enron first name (enron_name_denylist locals)."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, ".")
from simulator.scenario.builders.names import enron_names
locs, _ = enron_names()
efirst = {l.split(".")[0] for l in locs}
R = Path(sys.argv[1]); out = {}
for b in sorted(p.name for p in R.iterdir() if p.is_dir()):
    wrong = []
    for sd in sorted((R / b).glob("seed*/answer_key")):
        names = {}
        ag = json.loads((sd / "agents.json").read_text()) if (sd / "agents.json").exists() else []
        for a in (ag if isinstance(ag, list) else ag.values()):
            if isinstance(a, dict) and a.get("id"):
                names[a["id"]] = a.get("name") or a["id"].replace("_", " ")
        for l in (sd / "messages.jsonl").open():
            m = json.loads(l)
            if m["sender"].startswith("gm_") or m.get("writer") != "llm":
                continue
            first = (names.get(m["sender"]) or m["sender"].replace("_", " ")).split()[0].lower()
            lines = [x.strip() for x in m["body"].split("-----")[0].strip().splitlines() if x.strip()]
            sig = lines[-1].strip("-. ") if lines else ""
            if re.fullmatch(r"[A-Z][a-z]+", sig) and sig.lower() != first and sig.lower() not in ("thanks", "regards", "best", "cheers", "thank", "thx"):
                wrong.append(sig.lower())
    if wrong:
        out[b] = {"wrong_signoffs": len(wrong), "enron_first_name_share": round(sum(w in efirst for w in wrong) / len(wrong), 3),
                  "distinct": len(set(wrong)), "top": sorted(set(wrong), key=wrong.count, reverse=True)[:8]}
print(json.dumps(out, indent=1))