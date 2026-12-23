"""Scaled loss against the budget: python figures/fig_loss.py <beta> <out.pdf>"""
import glob
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

beta, out = float(sys.argv[1]), sys.argv[2]
SERIES = [("asa_g0.8", "ASA", "#257de0", "o"), ("b3", "Box Thirding", "#f47230", "s"),
          ("prose_c1", r"PROSE, $\nu=1$", "#00b894", "^")]
data = {}
for f in glob.glob(f"results/confirm2_b{beta:g}/q0_*.csv"):
    for line in open(f):
        v = line.split(",")
        data.setdefault(v[1], {}).setdefault(int(v[0]), []).append(
            (int(v[2]), float(v[6]) * int(v[2]) ** (1 / beta)))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 8,
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.linewidth": .5})
fig, ax = plt.subplots(figsize=(3.25, 2.05))
rng = np.random.default_rng(90)
for m, name, color, mark in SERIES:
    r = data[m]
    x = np.array([[u for _, u in sorted(r[s])] for s in sorted(r)])
    t = np.array([u for u, _ in sorted(next(iter(r.values())))])
    x, t = x[:, t >= 1024], t[t >= 1024]
    boot = x[rng.integers(len(x), size=(5000, len(x)))].mean(1)
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    ax.fill_between(t, lo, hi, color=color, alpha=.16, lw=0)
    ax.plot(t, x.mean(0), color=color, marker=mark, ms=3.4, lw=1.3, mec="white", mew=.4, label=name)
limit = math.gamma(1 + 1 / beta) * (beta / (beta - 1)) ** (1 / beta)
ax.axhline(limit, color="#52514e", lw=.8, ls=(0, (4, 2)), label="Limit")
ax.set_xscale("log", base=2)
ax.set_xticks([2 ** k for k in range(10, 23, 3)])
ax.minorticks_off()
ax.set_xlabel("Budget $T$")
ax.set_ylabel(rf"Scaled loss $T^{{1/{beta:g}}}\,\mathbb{{E}}[y_T]$")
ax.grid(axis="y", color="#e1e0d9", lw=.4)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.46, 1.0), handlelength=2,
          columnspacing=1.4, borderaxespad=0, labelspacing=.3)
fig.savefig(out, bbox_inches="tight", pad_inches=.02)
