"""Per-feature separation of two worlds in triangulation caches (same features as the side lengths).
usage: exp11_features.py OUT.json WORLD_A WORLD_B LABEL=cache.pkl [LABEL=cache.pkl ...]
d = standardized mean difference (pooled sd), ks = two-sample KS statistic, medians per world."""
import json
import math
import os
import pickle
import sys

import numpy as np
from scipy.stats import ks_2samp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import __main__  # noqa: E402
import simulator.evaluation.triangulation as T  # noqa: E402

__main__.Packs = T.Packs
out_path, wa, wb = sys.argv[1], sys.argv[2], sys.argv[3]
res = {}
for spec in sys.argv[4:]:
    label, path = spec.split("=", 1)
    c = pickle.loads(open(path, "rb").read())["by_world"]
    for unit in ("mailbox", "group"):
        A, B = c[wa]["packets"][unit].Xs, c[wb]["packets"][unit].Xs
        rows = {}
        for j, f in enumerate(T.FEATURES[unit]):
            a, b = A[:, j], B[:, j]
            sd = math.sqrt((a.var() + b.var()) / 2) or 1e-9
            rows[f] = {"median_a": round(float(np.median(a)), 3), "median_b": round(float(np.median(b)), 3),
                       "d": round(float((a.mean() - b.mean()) / sd), 2), "ks": round(float(ks_2samp(a, b).statistic), 3)}
        res[f"{label}|{unit}"] = {"worlds": [wa, wb], "n": [int(A.shape[0]), int(B.shape[0])], "features": rows}
open(out_path, "w").write(json.dumps(res, indent=1))
print("wrote", out_path)
