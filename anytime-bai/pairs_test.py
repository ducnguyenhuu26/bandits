"""Out-of-sample test of the rule fixed on the MNIST pairs (docs/MORE_BASELINES.md). python pairs_test.py"""
import csv
import glob
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

d = defaultdict(lambda: defaultdict(list))
for path in glob.glob("results/more_pairs2/*.csv"):
    name = path.replace("\\", "/").split("/")[-1].split("_")[0]
    for r in csv.reader(open(path)):
        if int(r[2]) == 2**13:
            for c, rule in ((5, "index"), (6, "own"), (8, "kl")):
                d[r[1], rule][name].append(float(r[c]))
rng = np.random.default_rng(0)
for data in ("fashionmnist", "kmnist", ""):
    names = sorted(n for n in d["b3", "own"] if n.startswith(data))
    e = np.array([1 - max(map(float, open(f"data/pairs/{n}.means"))) for n in names])
    L = {k: np.array([np.mean(v[n]) for n in names]) for k, v in d.items()}
    draw = rng.integers(0, len(names), (5000, len(names)))
    print(f"\n{data or 'both'}: {len(names)} pairs, {min(len(d['b3', 'own'][n]) for n in names)} seeds, best error {e.min():.4f} to {e.max():.4f}")
    for rule, cut in (("index", .018), ("kl", .023)):
        z = np.log(L["prose_c1", "own"] / L["asa_g0.8", rule])
        ok = (z > 0) == (e < cut)
        print(f"  {rule:5} rule right {ok.sum()}/{len(ok)} = {ok.mean():.3f} | below: ahead {(z[e < cut] > 0).sum()}/{(e < cut).sum()}"
              f" above: ahead {(z[e >= cut] > 0).sum()}/{(e >= cut).sum()} | spearman {spearmanr(-z, e).statistic:.3f}"
              f" | majority {max((z > 0).mean(), (z < 0).mean()):.3f} | wrong at", np.sort(e[~ok]).round(4))
        for k in (("prose_c1", "own"), ("prose_c1", "index"), ("b3", "own"), ("b3", "index"), ("asha4", "own"), ("asha4", "index"),
                  ("doubling", "own"), ("bsh_half", "own")):
            y = np.log(L[k] / L["asa_g0.8", rule])
            print(f"      {k[0]:9}{k[1]:6}/ASA {np.exp(y.mean()):.3f} [{', '.join('%.3f' % v for v in np.exp(np.percentile(y[draw].mean(1), [2.5, 97.5])))}]")
