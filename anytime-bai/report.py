"""Paired report: python report.py <folder> <beta> [--col ctrl] [--level .95] [--ref asa]

Per reservoir file prefix: share of new arms, scaled loss at the last budget,
AUC (mean of T^(1/beta) x loss over t >= 2^10), and the paired difference
(method - ref) of both with whole-seed bootstrap intervals. beta = 0 leaves the
loss unscaled. Files come from price.py or stress.py.
"""
import argparse
import re
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("folder")
p.add_argument("beta", type=float)
p.add_argument("--col", default="ctrl", choices=["post", "ctrl", "native", "cautious"])
p.add_argument("--level", type=float, default=.95)
p.add_argument("--ref", default="asa")
a = p.parse_args()
data = {}
for f in Path(a.folder).glob("*_*.csv"):
    group = re.fullmatch(r"(.+)_(\d+)", f.stem)[1]
    for line in f.read_text().split():
        v = line.split(",")
        stress = len(v) < 9
        col = {"post": 5, "ctrl": 5 if stress else 6, "native": 6 if stress else 7,
               "cautious": 7 if stress else 9}[a.col]
        t = int(v[2])
        x = float(v[col]) * (t ** (1 / a.beta) if a.beta else 1)
        data.setdefault(group, {}).setdefault(v[1], {}).setdefault(int(v[0]), []).append(
            (t, int(v[3]) / t, x))
q = [(1 - a.level) / 2, (1 + a.level) / 2]
for group, methods in sorted(data.items()):
    seeds = sorted(set.intersection(*(set(m) for m in methods.values())))
    draws = np.random.default_rng(90).integers(len(seeds), size=(5000, len(seeds)))
    x = {m: np.array([sorted(r[s]) for s in seeds]) for m, r in methods.items()}
    end = {m: v[:, -1, 2] for m, v in x.items()}
    auc = {m: v[:, v[0, :, 0] >= 1024, 2].mean(1) for m, v in x.items()}
    T = int(next(iter(x.values()))[0, -1, 0])
    print(f"\n{group}: {len(seeds)} seeds, T = 2^{T.bit_length() - 1}, {a.col}, "
          f"{a.level:.1%} intervals of (method - {a.ref})")
    for m in x:
        line = f"  {m:14s} share {x[m][:, -1, 1].mean():.3f}"
        for name, v in (("end", end), ("auc", auc)):
            line += f" | {name} {v[m].mean():.4f}"
            if m != a.ref:
                d = v[m] - v[a.ref]
                lo, hi = np.quantile(d[draws].mean(1), q)
                line += f" {d.mean():+.4f} [{lo:+.4f},{hi:+.4f}]{'*' if lo * hi > 0 else ' '}"
        print(line)
