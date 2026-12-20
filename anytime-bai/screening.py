"""Check matched flows and estimate paired contrasts for the screening panel."""

import argparse
import csv
from itertools import groupby
from pathlib import Path

import numpy as np

from mechanism import load_panel


GLOBAL = "fixed_beta13"
MATCHED = {GLOBAL, "local_winner", "local_loser", "local_both", "fixed_triple"}


def check_flows(directory, axes):
    # The runner writes all methods of a seed together. Keep only one block.
    expected = len(axes[0]) * len(axes[-1])
    blocks = 0
    with (directory / "levels.csv").open(newline="") as file:
        rows = csv.DictReader(file)
        for key, block in groupby(rows, lambda r: (r["distribution"], r["seed"])):
            flows = {name: [] for name in MATCHED}
            for row in block:
                if row["method"] in flows:
                    flows[row["method"]].append(tuple(row[field] for field in (
                        "t", "m", "occupancy", "promotions", "pending"
                    )))
            if not flows[GLOBAL] or any(v != flows[GLOBAL] for v in flows.values()):
                raise ValueError(f"Unmatched promotion schedule at {key}")
            blocks += 1
    if blocks != expected:
        raise ValueError("Incomplete flow data")


def contrasts(scores):
    promote = scores[GLOBAL] - scores["local_winner"]
    retire = scores[GLOBAL] - scores["local_loser"]
    return {
        "global_vs_local": scores[GLOBAL] - scores["local_both"],
        "promotion_only": promote,
        "retirement_only": retire,
        "interaction": promote - (scores["local_loser"] - scores["local_both"]),
        "legacy_triple": scores[GLOBAL] - scores["fixed_triple"],
        "adaptive_vs_fixed": scores["ours"] - scores["fixed_beta12"],
        "adaptive_vs_b3": scores["ours"] - scores["b3"],
        "reserve": scores["ours"] - scores["no_reserve"],
    }


def analyze(directory):
    axes, data = load_panel(directory)
    check_flows(directory, axes)
    laws, rules, methods, budgets, seeds = axes
    x = np.log(budgets)
    auc = np.trapezoid(data, x, axis=3) / np.ptp(x)
    rng = np.random.default_rng(202701)
    weights = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)),
                              size=5000) / len(seeds)
    with (directory / "screening.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "law", "rule", "contrast", "delta",
                         "low95", "high95", "low98_75", "high98_75"])
        for metric, values in [("auc", auc), ("terminal", data[:, :, :, -1])]:
            panel = np.concatenate([values, values.mean(axis=0, keepdims=True)])
            scores = dict(zip(methods, panel.transpose(2, 0, 1, 3)))
            for name, delta in contrasts(scores).items():
                draws = delta.reshape(-1, len(seeds)) @ weights.T
                interval = np.quantile(draws, [0.025, 0.975, 0.00625, 0.99375], axis=1)
                bounds = interval.reshape(4, *delta.shape[:2])
                for i, law in enumerate([*laws, "macro"]):
                    for j, rule in enumerate(rules):
                        result = [delta[i, j].mean(), *bounds[:, i, j]]
                        writer.writerow([metric, law, rule, name, *result])
                        if law == "macro" and metric == "auc":
                            if rule == "controlled" or name == "adaptive_vs_b3":
                                print(rule, name, *np.round(result, 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    analyze(parser.parse_args().directory)
