"""New baselines on Beta(1,b): python beta_more_report.py <b>. Common index and own rule, scaled loss."""
import csv
import glob
import sys
from collections import defaultdict

import numpy as np

b = float(sys.argv[1])
d = defaultdict(dict)
for path in glob.glob(f"results/more_beta_{sys.argv[1]}/*.csv"):
    for r in csv.reader(open(path)):
        t = int(r[2])
        m, _, k = r[1].partition("@")
        if k and t != 2 ** int(k):
            continue  # SiRI counts only at the horizon it was told
        for c, rule in ((5, "index"), (6, "own")):
            d[m, rule][r[0], t] = float(r[c]) * t ** (1 / b)
ref = d["asa_g0.8", "index"]
seeds = sorted({s for s, _ in ref})
draw = np.random.default_rng(0).integers(0, len(seeds), (5000, len(seeds)))
f = lambda v: "%.3f [%.3f,%.3f]" % (v.mean(), *np.percentile(v[draw].mean(1), [2.5, 97.5]))
for (m, rule), v in d.items():
    T = sorted({t for _, t in v if t >= 1024})
    x, y = (np.array([[z[s, t] for t in T] for s in seeds]) for z in (v, ref))
    print(f"{m:18}{rule:6} end {x[:, -1].mean():.3f} diff {f(x[:, -1] - y[:, -1])} | avg over {len(T)} budgets"
          f" {x.mean():.3f} diff {f((x - y).mean(1))}", *(["|", x.mean(0).round(2), y.mean(0).round(2)] if len(T) < 9 else []))
