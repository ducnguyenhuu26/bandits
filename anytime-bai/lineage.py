"""Independent diagnostic for the frozen fixed-quota policies."""

import argparse
import csv
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


FIELDS = "seed,method,t,m,k,n,latest,bound,perfect,loss,optimal_loss,regret"


def run(task):
    binary, seed, count, horizon = task
    return subprocess.check_output(
        [str(binary), str(seed), str(count), str(horizon)], text=True
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    first, reps, horizon = (83000, 512, 2**20) if args.full else (82000, 64, 2**17)
    output = Path("results") / ("lineage_full" if args.full else "lineage_check")
    output.mkdir(parents=True, exist_ok=True)
    binary = output.resolve() / ("lineage.exe" if os.name == "nt" else "lineage")
    subprocess.run(["g++", "-O3", "-std=c++17", "-Isrc", "tests/lineage.cpp",
                    "-o", str(binary)], check=True)
    tasks = [(binary, seed, 4, horizon) for seed in range(first, first + reps, 4)]
    raw = output / "records.csv"
    with ThreadPoolExecutor(args.workers) as pool, raw.open("w") as file:
        print(FIELDS, file=file)
        for i, chunk in enumerate(pool.map(run, tasks), 1):
            file.write(chunk)
            if i % 8 == 0:
                print(i, "/", len(tasks), flush=True)
    data = np.genfromtxt(raw, delimiter=",", names=True, dtype=None, encoding="ascii")
    rng = np.random.default_rng(82)
    draws = rng.integers(reps, size=(5000, reps))
    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["t", "m", "global_latest_fraction", "local_latest_fraction",
                         "fifo_bound_fraction", "global_perfect", "local_perfect",
                         "metric", "global", "local", "delta", "low", "high"])
        for t in 2 ** np.arange(6, horizon.bit_length()):
            rows = data[data["t"] == t]
            g = rows[rows["method"] == "fixed_beta13"]
            l = rows[rows["method"] == "local_winner"]
            for block in [g, l]:
                if not np.array_equal(block["seed"], np.arange(first, first + reps)):
                    raise ValueError("Missing or unpaired seeds")
            if any(not np.array_equal(g[k], l[k]) for k in ("n", "k", "m")):
                raise ValueError("Schedule mismatch")
            for key in ["loss", "optimal_loss", "regret"]:
                delta = g[key] - l[key]
                ci = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
                writer.writerow([t, g["m"][0], np.mean(g["latest"] / g["n"]),
                                 np.mean(l["latest"] / l["n"]), np.mean(l["bound"] / l["n"]),
                                 g["perfect"].mean(), l["perfect"].mean(), key,
                                 g[key].mean(), l[key].mean(), delta.mean(), *ci])


if __name__ == "__main__":
    main()
