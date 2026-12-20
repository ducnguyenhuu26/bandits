"""Paired, seed-block bootstrap for the fixed five-population panel."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


FIXED = ["fixed_beta12", "fixed_beta13", "fixed_beta15", "fixed_cap"]


def load_panel(directory):
    config = json.loads((directory / "manifest.json").read_text())["config"]
    axes = [
        config["distributions"],
        config["readouts"],
        config["methods"],
        config["checkpoints"],
        range(config["base_seed"], config["base_seed"] + config["replicates"]),
    ]
    indices = [{key: i for i, key in enumerate(axis)} for axis in axes]
    panel = np.full(tuple(map(len, axes)), np.nan)
    with (directory / "records.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            key = (
                row["distribution"], row["readout"], row["method"],
                int(row["t"]), int(row["seed"]),
            )
            position = tuple(index[value] for index, value in zip(indices, key))
            if not np.isnan(panel[position]):
                raise ValueError(f"Duplicate {key}")
            gaps = [float(row[name]) for name in (
                "discovery_gap", "screening_gap", "estimation_gap"
            )]
            regret = float(row["simple_regret"])
            if min(gaps) < 0 or abs(sum(gaps) - regret) > 1e-10:
                raise ValueError(f"Bad decomposition {key}")
            panel[position] = regret
    if not np.isfinite(panel).all():
        raise ValueError("Incomplete panel")
    return axes, panel


def analyze(directory, selection, diagnostic=False):
    axes, regrets = load_panel(directory)
    populations, readouts, methods, budgets, seeds = axes
    log_t = np.log(budgets)
    auc = np.trapezoid(regrets, log_t, axis=3) / np.ptp(log_t)
    if diagnostic:
        choice = "none (exploratory panel)"
    elif selection:
        locked = json.loads(selection.read_text())
        if set(seeds).intersection(locked["seeds"]):
            raise ValueError("Selection and evaluation seeds overlap")
        if axes[:2] != locked["axes"][:2] or locked["fixed"] not in methods:
            raise ValueError("Different benchmark design")
        choice = locked["fixed"]
    else:
        scores = auc[:, readouts.index("shared_eb")].mean(axis=(0, 2))
        choice = min(FIXED, key=lambda name: scores[methods.index(name)])
        lock = dict(fixed=choice, axes=axes[:4], seeds=list(seeds))
        (directory / "selection.json").write_text(json.dumps(lock, indent=2))

    print("Selected fixed schedule", choice)
    comparisons = [("ours", method) for method in methods if method != "ours"]
    comparisons.append(("fixed_beta13", "fixed_triple"))
    rng = np.random.default_rng(4301)
    weights = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)),
                              size=5000) / len(seeds)
    with (directory / "paired.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "population", "readout", "left", "right",
                         "mean_left", "mean_right", "delta", "low", "high",
                         "low_98_75", "high_98_75"])
        for metric, data in [("auc", auc), ("terminal", regrets[:, :, :, -1])]:
            # Match the same seed across all distributions before resampling.
            panel = np.concatenate([data, data.mean(axis=0, keepdims=True)])
            for left, right in comparisons:
                a = panel[:, :, methods.index(left)]
                b = panel[:, :, methods.index(right)]
                differences = a - b
                samples = differences.reshape(-1, len(seeds)) @ weights.T
                bounds = np.quantile(
                    samples, [0.025, 0.975, 0.00625, 0.99375], axis=1
                )
                low, high, adjusted_low, adjusted_high = bounds.reshape(4, *a.shape[:2])
                for i, population in enumerate([*populations, "macro"]):
                    for j, readout in enumerate(readouts):
                        row = [metric, population, readout, left, right,
                               a[i, j].mean(), b[i, j].mean(),
                               differences[i, j].mean(), low[i, j], high[i, j],
                               adjusted_low[i, j], adjusted_high[i, j]]
                        writer.writerow(row)
                        if population == "macro" and metric == "auc":
                            if readout == "shared_eb" or right == "b3":
                                print(*row[2:5], *(round(x, 6) for x in row[5:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    analyze(args.directory, args.selection, args.diagnostic)
