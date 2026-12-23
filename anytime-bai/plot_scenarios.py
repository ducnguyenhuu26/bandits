"""Figures for the scenarios: python plot_scenarios.py <folder>."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

from stress_report import load

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.linewidth": .8})
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
out, rng = Path(sys.argv[1]), np.random.default_rng(0)


def curve(ax, t, v, start=2**8, **kw):
    keep = t >= start
    w = rng.multinomial(len(v), np.ones(len(v)) / len(v), 4000)
    lo, hi = np.quantile(w @ v / len(v), [.025, .975], axis=0)
    ax.fill_between(t[keep], lo[keep], hi[keep], color=kw["color"], alpha=.16, lw=0)
    ax.plot(t[keep], v.mean(0)[keep], lw=1.3, ms=3, mew=.8, **kw)


def finish(ax, title, ylabel, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks([2.0**k for k in ticks])
    ax.minorticks_off()
    ax.grid(axis="y", lw=.5, alpha=.35)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel("Budget $T$")
    ax.set_ylabel(ylabel)


C = load("results/sc_control")
D = load("results/sc_captions")
keys = list(D)
captions = (D[keys[0]][0], {m: np.stack([D[g][1][m].mean(0) for g in keys]) for m in D[keys[0]][1]})
# rule of the baselines: the better of common index (1) and own rule (2) at the last budget
panels = [("CartPole", *C["cartpole"], 1, "Failure rate"), ("Acrobot", *C["acrobot"], 1, "Failure rate"),
          ("MountainCar", *C["mountaincar"], 2, "Failure rate"), ("Captions", *captions, 2, "Gap to best caption")]
fig, axes = plt.subplots(1, 4, figsize=(6.75, 1.85))
for ax, (title, t, x, rule, ylabel) in zip(axes, panels):
    for m in ("b3", "prose_c1"):
        assert x[m][:, -1, rule].mean() <= x[m][:, -1, 3 - rule].mean(), (title, m)
    curve(ax, t, x["b3"][..., rule], color=ORANGE, marker="s", label="Box Thirding")
    curve(ax, t, x["prose_c1"][..., rule], color=GREEN, marker="^", label=r"PROSE, $\nu=1$")
    curve(ax, t, x["asa_g0.8"][..., 4], color=BLUE, marker="o", mfc="white", ls=(0, (4, 2)), label="ASA, bound")
    curve(ax, t, x["asa_g0.8"][..., 1], color=BLUE, marker="o", label="ASA")
    if title != "Captions":
        ax.set_yscale("log")
    else:
        ax.set_ylim(0, None)
    finish(ax, title, ylabel, (8, 10, 12) if title == "Captions" else (8, 11, 14, 17))
axes[2].set_yticks([.06, .1, .2], ["0.06", "0.1", "0.2"])
axes[1].set_yticks([.003, .01, .03], ["0.003", "0.01", "0.03"])
for ax in axes[1:3]:
    ax.minorticks_off()
h, l = axes[0].get_legend_handles_labels()
fig.legend([h[i] for i in (3, 2, 0, 1)], [l[i] for i in (3, 2, 0, 1)], loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, .94), w_pad=.6)
fig.savefig(out / "bandits_scenarios.pdf")

(t, x), = load("results/sc_guess").values()
fig, ax = plt.subplots(figsize=(3.25, 2.2))
shades = ["#c9c8c2", "#aaa9a3", "#8b8a84", "#6c6b66", "#4d4c48"]
for k, shade in zip(range(12, 21, 2), shades):
    v = x[f"halving@{k}"][..., 1].mean(0)
    ax.plot(t, v, color=shade, lw=1.2)
    ax.plot(2**k, v[list(t).index(2**k)], "D", color=shade, ms=4)
    ax.annotate(f"$2^{{{k}}}$", (t[-1], v[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5)
curve(ax, t, x["asa_g0.8"][..., 1], start=64, color=BLUE, marker="o")
ax.annotate("ASA", (t[-1], x["asa_g0.8"][:, -1, 1].mean()), xytext=(4, -2), textcoords="offset points", va="center",
            fontsize=8, color=BLUE)
ax.set_yscale("log")
finish(ax, "", "Loss", (6, 10, 14, 18))
fig.tight_layout()
fig.savefig(out / "bandits_wrong_budget.pdf")
