"""Print every world-world side of a triangulation (structure energy, CI, top features), per unit."""
import json
import sys

d = json.load(open(sys.argv[1]))
tag = sys.argv[2] if len(sys.argv) > 2 else ""
for unit in ("mailbox", "group"):
    st = d["units"][unit]["sides"]["structure"]
    en, pf = st["energy"], st["per_feature"]
    print(f"[{tag}] {unit}  (Enron drift {en['enron|enron_early']['value']:.2f})")
    rows = []
    for k, v in en.items():
        if " - " in k or k.startswith("enron"):
            continue
        a, _, b = k.partition("|")
        top = sorted(((f, x["ks"]) for f, x in (pf.get(k) or {}).items()), key=lambda y: -y[1])[:3]
        rows.append((a, b, v["value"], v["ci95"], top))
    for a, b, val, ci, top in rows:
        if tag not in ("relabel",) and "v10" not in (a, b) and "v10_fit" not in (a, b):
            continue
        print(f"   {a:>24s} - {b:<24s} {val:5.2f} [{ci[0]:.2f},{ci[1]:.2f}]  " +
              ", ".join(f"{f} {x:.2f}" for f, x in top))
