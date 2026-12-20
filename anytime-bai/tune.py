"""Tune the allocation schedule only. Run from anytime-bai after building bai."""

import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


BASE = json.loads(Path("configs/mechanism.json").read_text())
LAWS = BASE["distributions"]
OUT = Path("results/schedule_search")
DEFAULT = (1, 2 / 3, 1.125, 3)
GRID = [
    (reserve, gamma, eta, cap)
    for reserve in (0.25, 1, 3)
    for gamma, eta in ((2 / 3, 1.125), (0.5, 1.5), (0.75, 1.5), (0.5, 0.85))
    for cap in (3, 4)
]


def simulate(task):
    index, params, law = task
    path = OUT / f"{index}_{law}.csv"
    args = [
        "build/bai", "32768", "60000", "64", law, "ours",
        ",".join(map(str, BASE["checkpoints"])), "shared_eb",
        "0.05", *map(str, params), "0.5", "10:0",
    ]
    with path.open("wb") as output:
        subprocess.run(args, stdout=output, check=True)
    with path.open(newline="") as file:
        rows = list(csv.reader(file))
    budgets = BASE["checkpoints"]
    assert [(int(r[0]), int(r[4])) for r in rows] == [
        (seed, t) for seed in range(60000, 60064) for t in budgets
    ]
    values = np.array([float(r[9]) for r in rows]).reshape(64, -1)
    x = np.log(budgets)
    return np.trapezoid(values, x, axis=1).mean() / np.ptp(x)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    tasks = [(i, p, law) for i, p in enumerate(GRID) for law in LAWS]
    with ThreadPoolExecutor(max_workers=8) as pool:
        scores = np.array(list(pool.map(simulate, tasks))).reshape(len(GRID), -1)
    with (OUT / "ranking.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["reserve", "gamma", "eta", "cap", "auc", *LAWS])
        for i in scores.mean(axis=1).argsort():
            writer.writerow([*GRID[i], scores[i].mean(), *scores[i]])
    best = GRID[scores.mean(axis=1).argmin()]
    print("Selected", best, "vs default", DEFAULT)
    config = BASE.copy()
    config.update(base_seed=70000, replicates=384,
                  methods=["ours", "b3", "fixed_beta12", "fixed_beta13", "fixed_triple"])
    for name, settings in [("tuned", best), ("original", DEFAULT)]:
        config["ours"].update(zip(["reserve", "gamma", "eta", "cap_divisor"], settings))
        if name == "original":
            config["methods"] = ["ours"]
        Path(f"configs/{name}_check.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
