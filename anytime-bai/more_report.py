"""python more_report.py <folder> [first log2 budget]: mean loss x1000 by budget (common index | own rule | kl),
and paired bootstrap of (method - asa) at T and averaged over budgets, per problem."""
import csv
import glob
import sys
from collections import defaultdict

import numpy as np

folder, lo = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
data = defaultdict(lambda: defaultdict(dict))
for path in glob.glob(f"{folder}/*.csv"):
    name = path.replace("\\", "/").split("/")[-1].rsplit("_", 1)[0]
    for r in csv.reader(open(path)):
        data[name][r[1]][r[0], int(r[2])] = [float(r[c]) for c in (5, 6, 8)]
rng = np.random.default_rng(0)
for name, d in sorted(data.items()):
    seeds = sorted({s for s, _ in d["asa_g0.8"]})
    T = sorted({t for _, t in d["asa_g0.8"] if t >= 2**lo})
    X = {m: 1000 * np.array([[v[s, t] for t in T] for s in seeds]) for m, v in d.items()}  # seed, t, rule
    draw = rng.integers(0, len(seeds), (4000, len(seeds)))
    print(f"\n{name}: {len(seeds)} seeds; loss x1000 at 2^k, k =", *[len(bin(t)) - 3 for t in T])
    for m, x in X.items():
        for c, rule in enumerate(("index", "own", "kl")):
            if rule == "kl" and m[:3] != "asa" or rule == "own" and m[:3] == "asa":
                continue
            z = x[:, :, c] - X["asa_g0.8"][:, :, 0]
            out = [f"{v.mean():.3g} [{q[0]:.3g},{q[1]:.3g}]" for v in (z[:, -1], z.mean(1))
                   for q in [np.percentile(v[draw].mean(1), [2.5, 97.5])]]
            print(f"  {m:11}{rule:6}", *[f"{v:7.3g}" for v in x[:, :, c].mean(0)], "| end", out[0], "| avg", out[1])
