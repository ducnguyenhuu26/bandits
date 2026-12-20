"""Summarize how the policy spends its paid pulls at each checkpoint."""

import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np


def summarize(directory):
    groups = defaultdict(list)
    with (directory / "records.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["readout"] != "shared_eb":
                continue
            t = int(row["t"])
            key = row["distribution"], row["method"], t
            groups[key].append([
                int(row["discoveries"]) / t,
                int(row["max_pulls"]),
                float(row["discovery_gap"]),
                float(row["screening_gap"]),
                float(row["estimation_gap"]),
                float(row["simple_regret"]),
                float(row["miss_0.05"]),
            ])
    with (directory / "allocation.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "population", "method", "budget", "n", "discovery_fraction",
            "max_pulls", "discovery_gap", "screening_gap", "estimation_gap",
            "regret", "miss_0.05",
        ])
        for key, values in sorted(groups.items()):
            writer.writerow([*key, len(values), *np.mean(values, axis=0)])


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
