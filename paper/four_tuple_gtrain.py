"""Four-tuples vs D_G-train (reconstruction of results/four_tuple_gtrain_simv1.json; no script was committed).
  python paper/four_tuple_gtrain.py OUT.json meridian_2001=DIR1,DIR2,... gulfstar_2026=DIR1,...
Per seed: reply rate, latency KS vs Enron G-train core, reciprocity, path length, clustering, external share;
pooled latency KS over the seeds."""
import json, sys
sys.path.insert(0, ".")
from simulator.evaluation import structural as S

out = sys.argv[1]
real = S.load_real("enron", "G-train")
rs = S.summarize(real)
res = {"real_G-train": S.scalars(rs)}
for arg in sys.argv[2:]:
    world, dirs = arg.split("=", 1)
    tabs = [S.load_sim(d) for d in dirs.split(",")]
    per = []
    for t in tabs:
        ss = S.summarize(t)
        sc, d = S.scalars(ss), S.distances(rs, ss)
        per.append({"reply_rate": sc["reply_rate"], "ks_latency": d["latency_ks"], "reciprocity": sc["reciprocity"],
                    "path_length": sc["path_length"], "clustering": sc["clustering"],
                    "external_share": sc["external_share"]})
    pooled = S.summarize(S.concat(tabs))
    res[world] = {"per_seed": per, "pooled_ks_latency": S.distances(rs, pooled)["latency_ks"], "runs": dirs.split(",")}
open(out, "w").write(json.dumps(res, indent=1))
print(json.dumps({w: v.get("pooled_ks_latency") for w, v in res.items() if w != "real_G-train"}))
