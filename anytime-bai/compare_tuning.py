"""Compare a single validation-selected schedule on independent seed blocks."""

import csv
from pathlib import Path

import numpy as np

from mechanism import load_panel


def main():
    folder = Path("results/tuned_check")
    axes, new = load_panel(folder)
    old_axes, old = load_panel(Path("results/original_check"))
    for i in (0, 1, 3, 4):
        if axes[i] != old_axes[i]:
            raise ValueError("Holdout panels must match")
    laws, rules, methods, budgets, seeds = axes
    if min(seeds) <= 60063:
        raise ValueError("Search and test must be disjoint")
    data = np.concatenate([new, old], axis=2)
    methods = [*methods, "original"]
    x = np.log(budgets)
    auc = np.trapezoid(data, x, axis=3) / np.ptp(x)
    rng = np.random.default_rng(910)
    draws = rng.integers(0, len(seeds), (5000, len(seeds)))
    contrasts = [
        ("ours", "original"),
        ("ours", "b3"),
        ("ours", "fixed_beta12"),
        ("fixed_beta13", "fixed_triple"),
    ]
    with (folder / "contrasts.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "law", "rule", "left", "right", "mean_left",
                         "mean_right", "difference", "lower", "upper"])
        for metric, scores in [("auc", auc), ("terminal", data[:, :, :, -1])]:
            panel = np.concatenate([scores, scores.mean(axis=0, keepdims=True)])
            for i, law in enumerate([*laws, "macro"]):
                for j, rule in enumerate(rules):
                    for left, right in contrasts:
                        a = panel[i, j, methods.index(left)]
                        b = panel[i, j, methods.index(right)]
                        delta = a - b
                        ci = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
                        values = [a.mean(), b.mean(), delta.mean(), *ci]
                        writer.writerow([metric, law, rule, left, right, *values])
                        if law == "macro" and (metric == "auc" or rule == "shared_eb"):
                            print(metric, rule, left, right, *np.round(values, 6))


if __name__ == "__main__":
    main()
