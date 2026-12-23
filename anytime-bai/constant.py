"""Sharp-constant experiment driver (docs/PAPER_PLAN.md, revision 1).

Reports T^(1/beta) * E[post_loss] per method and checkpoint, where post_loss is
1 - max active posterior mean under the true Beta(1,beta) law, so its mean
estimates 1 - J_T. Predicted limits for Beta(1,3):
    dyadic (theory.md):  Gamma(4/3) * 1.635977^(1/3) = 1.05221
    any policy (conj.):  Gamma(4/3) * 1.5^(1/3)      = 1.02222
Paired contrasts use whole-seed bootstrap (5000 draws).

Seed ranges (disjoint from all earlier experiments):
    dev 90000-90063 (T = 2^18), main 91000-91255 (T = 2^22).
"""

import argparse
import csv
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FIELDS = "seed,method,t,n,depth,post_loss,ctrl_loss,regret_ctrl"
METHODS = "dyadic_known,dyadic_learned,dyadic_noreserve,unit_known,unit_learned,b3"
CONTRASTS = [("hybrid_known_16", "dyadic_known"), ("hybrid_known_64", "dyadic_known"),
             ("hybrid_learned_16", "dyadic_learned"), ("hybrid_learned_16", "b3"),
             ("unit_known", "dyadic_known"), ("unit_learned", "dyadic_learned"),
             ("dyadic_learned", "dyadic_known"), ("dyadic_known", "b3"),
             ("unit_learned", "b3"), ("dyadic_known", "dyadic_noreserve")]


def sum_dyadic(beta):
    total, m = 1.0, 1
    while m < 2**40:
        total += m * math.exp(math.lgamma(m + 1) + math.lgamma(beta + 1)
                              - math.lgamma(m + beta + 1))
        m *= 2
    return total


def predictions(beta):
    g = math.gamma(1 + 1 / beta)
    unit = beta / (beta - 1) if beta > 1 else float("inf")  # E[1/(1-mu)]
    return {"dyadic": g * sum_dyadic(beta) ** (1 / beta), "any": g * unit ** (1 / beta)}


def run(task):
    binary, seed, horizon, beta, methods = task
    return subprocess.check_output(
        [str(binary), str(seed), str(horizon), str(beta), methods], text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["dev", "main", "confirm"], default="dev")
    parser.add_argument("--reference", default="",
                        help="also contrast every method against this one")
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--methods", default=METHODS)
    parser.add_argument("--tag", default="")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    first, reps, horizon = {"dev": (90000, 64, 2**18), "main": (91000, 256, 2**22),
                             "confirm": (92000, 256, 2**22)}[args.stage]
    output = Path("results") / f"constant_{args.stage}_b{args.beta:g}{args.tag}"
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "records.csv"
    if not args.analyze_only:
        binary = output.resolve() / ("constant.exe" if os.name == "nt" else "constant")
        subprocess.run(["g++", "-O3", "-std=c++17", "-Isrc", "tests/constant.cpp",
                        "-o", str(binary)], check=True)
        tasks = [(binary, s, horizon, args.beta, args.methods)
                 for s in range(first, first + reps)]
        with ThreadPoolExecutor(args.workers) as pool, raw.open("w") as file:
            print(FIELDS, file=file)
            for i, chunk in enumerate(pool.map(run, tasks), 1):
                file.write(chunk)
                file.flush()
                if i % 16 == 0:
                    print(i, "/", reps, flush=True)
    analyze(raw, output, args.beta, first, reps, args.reference)


def analyze(raw, output, beta, first, reps, reference=""):
    data = np.genfromtxt(raw, delimiter=",", names=True, dtype=None, encoding="ascii")
    methods = list(dict.fromkeys(data["method"]))
    times = np.unique(data["t"])
    seeds = np.arange(first, first + reps)
    block = {}
    for m in methods:
        for t in times:
            r = data[(data["method"] == m) & (data["t"] == t)]
            r = r[np.argsort(r["seed"])]
            if not np.array_equal(r["seed"], seeds):
                raise ValueError(f"unpaired seeds {m} {t}")
            block[m, t] = r
    draws = np.random.default_rng(90).integers(reps, size=(5000, reps))
    pred = predictions(beta)
    with (output / "scaled.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "method", "discovery_fraction", "depth", "scaled_post",
                    "low95", "high95", "scaled_ctrl", "scaled_regret"])
        for t in times:
            scale = t ** (1 / beta)
            for m in methods:
                r = block[m, t]
                ci = np.quantile(r["post_loss"][draws].mean(axis=1) * scale, [.025, .975])
                w.writerow([t, m, r["n"].mean() / t, r["depth"].mean(),
                            r["post_loss"].mean() * scale, *ci,
                            r["ctrl_loss"].mean() * scale, r["regret_ctrl"].mean() * scale])
    with (output / "contrasts.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "left", "right", "ratio_post", "delta_scaled_post", "low95", "high95"])
        for t in times:
            scale = t ** (1 / beta)
            pairs = list(CONTRASTS)
            if reference:
                pairs += [(m, reference) for m in methods if m != reference]
            for a, b in dict.fromkeys(pairs):
                if a not in methods or b not in methods:
                    continue
                d = (block[a, t]["post_loss"] - block[b, t]["post_loss"]) * scale
                ci = np.quantile(d[draws].mean(axis=1), [.025, .975])
                w.writerow([t, a, b, block[a, t]["post_loss"].mean() /
                            block[b, t]["post_loss"].mean(), d.mean(), *ci])
    # Anytime summary: mean scaled posterior loss over dyadic checkpoints
    # t >= 2^10 (equal weight in log budget), per seed, then paired bootstrap.
    grid = times[times >= 2**10]
    auc = {m: np.mean([block[m, t]["post_loss"] * t ** (1 / beta) for t in grid], axis=0)
           for m in methods}
    with (output / "auc.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["left", "right", "left_auc", "right_auc", "delta", "low95", "high95",
                    "low99", "high99"])
        pairs = [(m, reference) for m in methods if reference and m != reference]
        for a, b in pairs + [(m, m) for m in methods]:
            d = auc[a] - auc[b]
            boot = d[draws].mean(axis=1)
            w.writerow([a, b, auc[a].mean(), auc[b].mean(), d.mean(),
                        *np.quantile(boot, [.025, .975]), *np.quantile(boot, [.005, .995])])
    print("predicted limits:", pred)
    print((output / "auc.csv").read_text())
    print((output / "scaled.csv").read_text())
    print((output / "contrasts.csv").read_text())


if __name__ == "__main__":
    main()
