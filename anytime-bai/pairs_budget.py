"""Where ASA and PROSE cross, by budget, over all 135 class pairs. python pairs_budget.py"""
import csv
import glob
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

d = defaultdict(list)
for path in glob.glob("results/more_pairs/*.csv") + glob.glob("results/more_pairs2/*.csv"):
    name = path.replace("\\", "/").split("/")[-1].split("_")[0]
    for r in csv.reader(open(path)):
        if r[1] == "asa_g0.8":
            d[name, int(r[2]), "index"].append(float(r[5]))
            d[name, int(r[2]), "kl"].append(float(r[8]))
        elif r[1] == "prose_c1":
            d[name, int(r[2]), "prose"].append(float(r[6]))
names = sorted({k[0] for k in d})
x = np.log([1 - max(map(float, open(f"data/pairs/{n}.means"))) for n in names])
rng = np.random.default_rng(0)
draw = rng.integers(0, len(names), (2000, len(names)))
for rule in ("index", "kl"):
    for k in range(6, 14):
        y = np.log([np.mean(d[n, 2**k, "prose"]) / np.mean(d[n, 2**k, rule]) for n in names])
        c = [np.exp(-b / a) for a, b in (np.polyfit(x[i], y[i], 1) for i in draw)]
        a, b = np.polyfit(x, y, 1)
        print(rule, f"2^{k} slope {a:+.3f} crossing {np.exp(-b / a):.4f} [{np.percentile(c, 2.5):.4f},{np.percentile(c, 97.5):.4f}]"
              f" ASA ahead {(y > 0).sum()}/135 spearman {spearmanr(x, y).statistic:+.2f}")
