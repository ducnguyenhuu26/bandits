"""Decompose paired AUC changes and audit equal discovery and promotion schedules."""

import argparse
import csv
from pathlib import Path

import numpy as np

from mechanism import load_panel


def audit(directory):
    axes, panel = load_panel(directory)
    populations, readouts, methods, budgets, seeds = axes
    lookup = [{key: i for i, key in enumerate(axis)}
              for axis in (populations, budgets, seeds)]
    pair = ["fixed_beta13", "fixed_triple"]
    stats = np.full((2, len(populations), len(budgets), len(seeds), 4), np.nan)

    def index(row):
        key = row["distribution"], int(row["t"]), int(row["seed"])
        return tuple(axis[value] for axis, value in zip(lookup, key))

    with (directory / "records.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["method"] in pair and row["readout"] == "controlled":
                pos = (pair.index(row["method"]), *index(row))
                stats[pos] = [float(row[k]) for k in (
                    "discoveries", "discovery_gap", "screening_gap", "estimation_gap"
                )]
    if not np.isfinite(stats).all() or not np.array_equal(stats[0, ..., :2], stats[1, ..., :2]):
        raise ValueError("Discovery counts or gaps differ")
    schedules = [{}, {}]
    with (directory / "levels.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["method"] in pair:
                key = (*index(row), int(row["m"]))
                schedules[pair.index(row["method"])][key] = tuple(
                    row[k] for k in ("occupancy", "promotions", "pending")
                )
    if not schedules[0] or schedules[0] != schedules[1]:
        raise ValueError("Unmatched schedules")
    log_t = np.log(budgets)

    def integrate(values):
        return np.trapezoid(values, log_t, axis=1).mean(axis=0) / np.ptp(log_t)

    def readout_change(method):
        data = panel[:, :, methods.index(method)]
        return integrate(data[:, readouts.index("shared_eb")] -
                         data[:, readouts.index("native")])

    effects = {
        "global_minus_triple_screening": integrate(stats[0, ..., 2] - stats[1, ..., 2]),
        "global_minus_triple_estimation": integrate(stats[0, ..., 3] - stats[1, ..., 3]),
        "b3_shared_eb_minus_native": readout_change("b3"),
        "ours_shared_eb_minus_native": readout_change("ours"),
    }
    rng = np.random.default_rng(4301)
    draws = rng.integers(0, len(seeds), (5000, len(seeds)))
    with (directory / "effects.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["contrast", "delta", "low", "high"])
        for name, values in effects.items():
            ci = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
            writer.writerow([name, values.mean(), *ci])
            print(name, values.mean(), ci)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
