"""Digit pairs (docs/MORE_BASELINES.md): the pair is the unit. python pairs_report.py"""
import csv
import glob
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

d = defaultdict(lambda: defaultdict(list))
for path in glob.glob("results/more_pairs/*.csv"):
    name = path.replace("\\", "/").split("/")[-1].split("_")[0]
    for r in csv.reader(open(path)):
        if int(r[2]) == 2**13:
            for c, rule in ((5, "index"), (6, "own"), (8, "kl")):
                d[r[1], rule][name].append(float(r[c]))
names = sorted(d["asa_g0.8", "index"])
error = np.array([1 - max(map(float, open(f"data/pairs/{n}.means"))) for n in names])
L = {k: np.array([np.mean(v[n]) for n in names]) for k, v in d.items()}
rng = np.random.default_rng(0)
draw = rng.integers(0, len(names), (5000, len(names)))
print(len(names), "pairs, best error from", error.min(), "to", error.max(), "| below .001:", (error < .001).sum(),
      "| above .01:", (error > .01).sum())
for ref in (("asa_g0.8", "index"), ("asa_g0.8", "kl")):
    print("\nreference", ref, "mean loss x1000", 1000 * L[ref].mean().round(5))
    for k, v in L.items():
        if k == ref or (k[1] == "kl" and k[0] != "asa_g0.8"):
            continue
        z = np.log(v / L[ref])
        q = np.exp(np.percentile(z[draw].mean(1), [2.5, 97.5]))
        s = spearmanr(-z, error)
        print(f"  {k[0]:11}{k[1]:6} loss {1000 * v.mean():6.2f}  ratio to ref {np.exp(z.mean()):.3f} [{q[0]:.3f},{q[1]:.3f}]"
              f"  ref ahead on {(z > 0).sum()}  spearman(ref/method, error) {s.statistic:+.2f} p {s.pvalue:.1g}")
order = np.argsort(error)
print("\nby best error, thirds: ASA / PROSE nu=1 own, index then kl")
for part in np.array_split(order, 3):
    print(f"  {error[part].min():.4f}-{error[part].max():.4f}", *[
        round(np.exp(np.mean(np.log(L["asa_g0.8", r][part] / L["prose_c1", "own"][part]))), 3) for r in ("index", "kl")])
