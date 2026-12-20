"""Plot mean regret curves from the complete paired summary."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    series = defaultdict(list)
    with args.summary.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["budget"] == "AUC":
                continue
            key = (row["distribution"], row["readout"], row["method"])
            series[key].append((int(row["budget"]), float(row["mean_regret"])))

    populations = sorted({key[0] for key in series})
    methods = ["ours", "b3", "prose", "bsh", "us"]
    labels = {"ours": "Ours", "b3": "B3", "prose": "PROSE (unverified)",
              "bsh": "BSH (unverified)", "us": "US"}
    for readout in sorted({key[1] for key in series}):
        fig, axes = plt.subplots(
            1, len(populations), figsize=(3.4 * len(populations), 4.1),
            sharey=True, squeeze=False,
        )
        for ax, population in zip(axes[0], populations):
            for method in methods:
                points = sorted(series.get((population, readout, method), []))
                if not points:
                    continue
                budget, regret = zip(*points)
                ax.plot(budget, regret, marker="o", markersize=3,
                        linewidth=2 if method == "ours" else 1.2,
                        label=labels[method])
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title(population)
            ax.set_xlabel("Paid pulls")
            ax.grid(alpha=0.2)
        axes[0][0].set_ylabel("Mean simple regret")
        handles, names = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, names, loc="lower center", ncol=5)
        fig.suptitle(f"Paired CPU pilot — {readout} readout")
        fig.tight_layout(rect=(0, 0.12, 1, 0.94))
        fig.savefig(args.summary.parent / f"curves_{readout}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
