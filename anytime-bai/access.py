"""E2 access diagnostic driver (docs/PAPER_PLAN.md).

Pilot: seeds 84000-84063, T=2^17.  Full: seeds 85000-85511, T=2^20.
Both ranges are disjoint from lineage (82000-83511) and confirmatory seeds.
"""

import argparse
import csv
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FIELDS = ("seed,method,t,m,n,deep,latest,deep_late,perfect,"
          "loss,optimal_loss,regret,native_regret")
METHODS = ["fixed_beta13", "local_winner", "b3", "ours"]
CONTRASTS = [("fixed_beta13", "local_winner"), ("fixed_beta13", "b3"),
             ("ours", "b3"), ("ours", "fixed_beta13")]
METRICS = ["loss", "optimal_loss", "regret", "native_regret"]


def run(task):
    binary, seed, count, horizon, law, prior_b = task
    return subprocess.check_output(
        [str(binary), str(seed), str(count), str(horizon), law, str(prior_b)],
        text=True)


def slope(t, y):
    """Descriptive least-squares slope of log y on log t (not a rate claim)."""
    keep = y > 0
    return np.polyfit(np.log(t[keep]), np.log(y[keep]), 1)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--law", default="beta_1_3")
    parser.add_argument("--prior-b", type=float, default=3.0)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    first, reps, horizon = (85000, 512, 2**20) if args.full else (84000, 64, 2**17)
    tag = "full" if args.full else "pilot"
    output = Path("results") / f"access_{tag}_{args.law}"
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "records.csv"
    if not args.analyze_only:
        binary = output.resolve() / ("access.exe" if os.name == "nt" else "access")
        subprocess.run(["g++", "-O3", "-std=c++17", "-Isrc", "tests/access.cpp",
                        "-o", str(binary)], check=True)
        tasks = [(binary, seed, 1, horizon, args.law, args.prior_b)
                 for seed in range(first, first + reps)]
        with ThreadPoolExecutor(args.workers) as pool, raw.open("w") as file:
            print(FIELDS, file=file)
            for i, chunk in enumerate(pool.map(run, tasks), 1):
                file.write(chunk)
                file.flush()
                if i % 16 == 0:
                    print(i, "/", len(tasks), flush=True)
    analyze(raw, output, first, reps)


def analyze(raw, output, first, reps):
    data = np.genfromtxt(raw, delimiter=",", names=True, dtype=None, encoding="ascii")
    seeds = np.arange(first, first + reps)
    rng = np.random.default_rng(84)
    draws = rng.integers(reps, size=(5000, reps))
    times = np.unique(data["t"])
    block = {}
    for method in METHODS:
        for t in times:
            rows = data[(data["method"] == method) & (data["t"] == t)]
            rows = rows[np.argsort(rows["seed"])]
            if not np.array_equal(rows["seed"], seeds):
                raise ValueError(f"Missing or unpaired seeds: {method} t={t}")
            block[method, t] = rows
    with (output / "access.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["t", "m", "method", "discoveries", "deep", "latest_fraction",
                         "late_share", "perfect", *METRICS])
        for t in times:
            for method in METHODS:
                r = block[method, t]
                deep = np.maximum(r["deep"], 1)
                writer.writerow([t, r["m"][0], method, r["n"].mean(), r["deep"].mean(),
                                 np.mean(r["latest"] / r["n"]),
                                 np.mean(r["deep_late"] / deep), r["perfect"].mean(),
                                 *[r[k].mean() for k in METRICS]])
    with (output / "contrasts.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["t", "metric", "left", "right", "left_mean", "right_mean",
                         "delta", "low95", "high95"])
        for t in times:
            for left, right in CONTRASTS:
                for key in METRICS:
                    a, b = block[left, t][key], block[right, t][key]
                    delta = a - b
                    ci = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
                    writer.writerow([t, key, left, right, a.mean(), b.mean(),
                                     delta.mean(), *ci])
    late = times[times >= times.max() // 64]
    with (output / "slopes.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "metric", "t_from", "t_to", "slope"])
        for method in METHODS:
            for key in METRICS:
                y = np.array([block[method, t][key].mean() for t in late])
                writer.writerow([method, key, late[0], late[-1], slope(late, y)])
    print((output / "access.csv").read_text())
    print((output / "slopes.csv").read_text())


if __name__ == "__main__":
    main()
