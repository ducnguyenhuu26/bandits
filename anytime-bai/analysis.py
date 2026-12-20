"""Summarize paired simple regret and log-budget AUC without dropping losses."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def confidence_interval(values, rng, draws=2000):
    values = np.asarray(values, dtype=float)
    if values.size == 1:
        return float(values[0]), float(values[0])
    samples = rng.integers(0, values.size, size=(draws, values.size))
    means = values[samples].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    groups = defaultdict(dict)
    curves = defaultdict(dict)
    with args.records.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            seed = int(row["seed"])
            t = int(row["t"])
            regret = float(row["simple_regret"])
            components = [float(row[name]) for name in (
                "discovery_gap", "screening_gap", "estimation_gap"
            )]
            if min(components) < -1e-10 or abs(sum(components) - regret) > 1e-10:
                raise ValueError("Regret decomposition mismatch")
            key = (row["variant"], row["distribution"], row["readout"])
            group = groups[(*key, t, row["method"])]
            if seed in group:
                raise ValueError("Duplicate result")
            group[seed] = regret
            curves[(*key, row["method"], seed)][t] = regret

    for (variant, population, readout, method, seed), curve in curves.items():
        budgets = sorted(curve)
        if len(budgets) < 2:
            continue
        log_budget = np.log(budgets)
        auc = np.trapezoid([curve[t] for t in budgets], log_budget)
        auc /= log_budget[-1] - log_budget[0]
        groups[(variant, population, readout, "AUC", method)][seed] = auc

    rng = np.random.default_rng(20271220)
    result = args.records.parent / "summary.csv"
    with result.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "variant", "distribution", "readout", "budget", "method", "n",
            "mean_regret", "ours_minus_method", "paired_ci_low", "paired_ci_high",
        ])
        for key, scores in groups.items():
            variant, population, readout, budget, method = key
            ours = groups.get((variant, population, readout, budget, "ours"))
            delta = low = high = ""
            if ours is not None:
                if scores.keys() != ours.keys():
                    raise ValueError(f"Unpaired seeds: {key}")
                differences = [ours[s] - scores[s] for s in sorted(scores)]
                delta = np.mean(differences)
                low, high = confidence_interval(differences, rng)
            writer.writerow([
                *key, len(scores), np.mean(list(scores.values())), delta, low, high,
            ])
    print(result)


if __name__ == "__main__":
    main()

