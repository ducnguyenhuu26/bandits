"""Loss of PROSE over loss of ASA against the error of the best arm, 135 class pairs. python plot_pairs.py <folder>"""
import csv
import glob
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": .8})
d = defaultdict(lambda: ([], []))
for path in glob.glob("results/more_pairs/*.csv") + glob.glob("results/more_pairs2/*.csv"):
    name = path.replace("\\", "/").split("/")[-1].split("_")[0]
    for r in csv.reader(open(path)):
        if int(r[2]) == 2**13:
            if r[1] == "asa_g0.8":
                d[name][0].append(float(r[5]))
            if r[1] == "prose_c1":
                d[name][1].append(float(r[6]))
fig, ax = plt.subplots(figsize=(3.25, 2.05), layout="constrained")
ax.axhline(1, color="#555555", lw=.8, zorder=1)
ax.axvline(.018, color="#555555", lw=.8, ls=(0, (3, 2)), zorder=1)
for data, label, marker, color in (("mnist", "MNIST", "o", "#257de0"), ("fashionmnist", "Fashion-MNIST", "^", "#f47230"),
                                   ("kmnist", "Kuzushiji-MNIST", "s", "#00b894")):
    names = [n for n in d if n.rstrip("0123456789") == data]
    assert len(names) == 45
    x = [1 - max(map(float, open(f"data/pairs/{n}.means"))) for n in names]
    ax.plot(x, [np.mean(d[n][1]) / np.mean(d[n][0]) for n in names], marker, ms=3.8, mec="white", mew=.4, color=color,
            label=label, zorder=2)
ax.set(xscale="log", yscale="log", xlabel="Error of the best arm", ylabel="Loss of PROSE / loss of ASA")
ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1], ["0.0001", "0.001", "0.01", "0.1"])
ax.set_yticks([.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
ax.minorticks_off()
ax.text(1e-4, .92, "PROSE better", va="top", color="#555555", fontsize=7)
ax.text(.17, 1.09, "ASA better", ha="right", va="bottom", color="#555555", fontsize=7)
ax.legend(frameon=False, loc="upper right", handletextpad=.1, borderaxespad=0, fontsize=7.5)
fig.savefig(f"{sys.argv[1]}/bandits_pairs2.pdf")
fig.savefig(f"{sys.argv[1]}/bandits_pairs.png", dpi=200)
