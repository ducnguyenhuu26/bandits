"""Main result figure: loss curves, share-of-new-arms law, class pairs. python plot_main.py <folder>"""
import csv
import glob
import sys
from collections import defaultdict
from math import gamma

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": .8})
BLUE, ORANGE, GREEN, GRAY = "#257de0", "#f47230", "#00b894", "#555555"
METHODS = (("asa_g0.8", "ASA", BLUE, "o"), ("b3", "Box Thirding", ORANGE, "s"), ("prose_c1", r"PROSE, $\nu=1$", GREEN, "^"))
rng = np.random.default_rng(0)
W = rng.multinomial(256, np.ones(256) / 256, 4000) / 256


def load(folder, q="0"):
    """method -> (seeds, budgets, [share, loss under the common index])"""
    d = defaultdict(dict)
    for path in glob.glob(f"results/{folder}/q{q}_*.csv"):
        for r in csv.reader(open(path)):
            if any(r[1] == m[0] for m in METHODS):
                d[r[1]].setdefault(int(r[0]), []).append((int(r[2]), int(r[3]) / int(r[2]), float(r[6])))
    return {m: np.array([v[s] for s in sorted(v)]) for m, v in d.items()}


def panel_loss(ax):
    data = load("confirm2_b3")
    data["asa_g0.8"] = load("confirm2_b3_g08")["asa_g0.8"]
    for m, label, color, marker in METHODS:
        x = data[m][:, data[m][0, :, 0] >= 2**10]
        t = x[0, :, 0]
        y = x[:, :, 2] * t**(1 / 3)
        ax.fill_between(t, *np.quantile(W @ y, [.025, .975], axis=0), color=color, alpha=.16, lw=0)
        ax.plot(t, y.mean(0), color=color, marker=marker, ms=3, lw=1.3, label=label)
    ax.axhline(gamma(4 / 3) * 1.5**(1 / 3), color=GRAY, lw=.9, ls=(0, (3, 2)))
    ax.text(2**10, 1.035, "limit", color=GRAY, fontsize=7, va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2.0**k for k in (10, 14, 18, 22)])
    ax.minorticks_off()
    ax.set(ylim=(.98, 2.02), xlabel="Budget $T$", ylabel=r"Scaled loss $T^{1/3}\,\mathrm{E}[y_T]$")
    ax.legend(frameon=False, fontsize=7, loc="upper right", borderaxespad=0, handlelength=1.6, labelspacing=.25,
              bbox_to_anchor=(1.03, 1.05))


def panel_share(ax):
    runs = [("confirm2_b1.5", "0", 1.5, 3, 1), ("confirm2_b2", "0", 2, 2, 1), ("confirm2_b3", "0", 3, 1.5, 1),
            ("confirm2_b5", "0", 5, 1.25, 1), ("confirm2_price", "0", 3, 1.25, .5), ("confirm2_price", "0.5", 3, 1.75, .5),
            ("confirm2_price", "0.8", 3, 3.25, .5)]
    grid = np.geomspace(.15, 1, 50)
    ax.plot(grid, 1 / grid, color=GRAY, lw=.9, ls=(0, (3, 2)), zorder=1)
    ax.fill_between(grid, .8, 1 / grid, color="#e9e8e4", lw=0, zorder=0)
    ax.text(.2, 1.15, "below the bound of\nCorollary 4.2", color=GRAY, fontsize=7, va="bottom")
    for folder, q, beta, price, c in runs:
        data = load(folder, q)
        if folder == "confirm2_b3":
            data["asa_g0.8"] = load("confirm2_b3_g08")["asa_g0.8"]
        limit = gamma(1 + 1 / beta) * (price / c)**(1 / beta)
        for m, _, color, marker in METHODS:
            x = data[m][:, -1]
            assert len(x) == 256
            k = x[:, 2] * x[0, 0]**(1 / beta) / limit
            lo, hi = np.quantile(W @ k, [.025, .975])**beta
            s, y = price * x[:, 1].mean(), k.mean()**beta
            print(f"{folder} q={q} {m:9s} T=2^{np.log2(x[0, 0]):.0f} C*d={s:.3f} bound={1 / s:.2f} factor={y:.2f} [{lo:.2f},{hi:.2f}]")
            ax.plot([s, s], [lo, hi], color=color, lw=.8, zorder=2)
            ax.plot(s, y, marker, color=color, ms=4, mec="white", mew=.4, zorder=3)
    ax.set(xscale="log", yscale="log", xlim=(.15, 1), ylim=(.9, 9), xlabel="Share of new arms relative to $1/C$",
           ylabel="Budget factor")
    ax.set_xticks([.2, .4, .6, 1], ["0.2", "0.4", "0.6", "1"])
    ax.set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.minorticks_off()


def panel_pairs(ax):
    d = defaultdict(lambda: ([], []))
    for path in glob.glob("results/more_pairs/*.csv") + glob.glob("results/more_pairs2/*.csv"):
        name = path.replace("\\", "/").split("/")[-1].split("_")[0]
        for r in csv.reader(open(path)):
            if int(r[2]) == 2**13:
                if r[1] == "asa_g0.8":
                    d[name][0].append(float(r[5]))
                if r[1] == "prose_c1":
                    d[name][1].append(float(r[6]))
    ax.axhline(1, color=GRAY, lw=.8, zorder=1)
    ax.plot([.018, .018], [.36, 3.2], color=GRAY, lw=.9, ls=(0, (3, 2)), zorder=1)
    for data, label, marker, color in (("mnist", "MNIST", "o", "#7a4fc9"), ("fashionmnist", "Fashion-MNIST", "D", "#d6457f"),
                                       ("kmnist", "Kuzushiji-MNIST", "v", "#c29a1b")):
        names = [n for n in d if n.rstrip("0123456789") == data]
        assert len(names) == 45
        x = [1 - max(map(float, open(f"data/pairs/{n}.means"))) for n in names]
        ax.plot(x, [np.mean(d[n][1]) / np.mean(d[n][0]) for n in names], marker, ms=3.4, mec="white", mew=.4, color=color,
                label=label, zorder=2)
    ax.set(xscale="log", yscale="log", xlabel="Error of the best arm", ylabel="Loss of PROSE / loss of ASA")
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1], ["$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$"])
    ax.set_yticks([.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    ax.set_ylim(.36, 16)
    ax.minorticks_off()
    ax.text(1e-4, 1.06, "ASA better", va="bottom", color=GRAY, fontsize=7)
    ax.text(1e-4, .93, "PROSE better", va="top", color=GRAY, fontsize=7)
    ax.legend(frameon=False, loc="upper right", handletextpad=.1, borderaxespad=0, fontsize=7, labelspacing=.25,
              bbox_to_anchor=(1.04, 1.05))


fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.05), layout="constrained")
fig.get_layout_engine().set(w_pad=.02, wspace=.04)
for ax, draw, title in zip(axes, (panel_loss, panel_share, panel_pairs),
                           ("(a) Beta$(1,3)$ means", "(b) Seven reservoirs", "(c) Choosing a classifier")):
    draw(ax)
    ax.set_title(title, fontsize=8.5)
fig.savefig(f"{sys.argv[1]}/bandits_main.pdf")
fig.savefig(f"{sys.argv[1]}/bandits_main.png", dpi=220)
