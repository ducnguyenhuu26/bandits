"""Price-of-discovery experiment (docs/EXPERIMENT_SCENARIOS.md, S2). Resumable.

Each (q, seed) is written to its own file as soon as it ends; a rerun skips
finished files. Settings are stored and must match on resume.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FIELDS = "seed,method,t,n,depth,post_loss,ctrl_loss,native_loss,regret_ctrl,cautious_loss"


def limit(b, w, q):
    if b <= 1:
        return math.inf
    price = w * b / (b - 1) + (1 - w) / (1 - q)
    return math.gamma(1 + 1 / b) * (price / w) ** (1 / b)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=int, default=90000)
    p.add_argument("--reps", type=int, default=64)
    p.add_argument("--log2T", type=int, default=18)
    p.add_argument("--beta", type=float, default=3)
    p.add_argument("--weight", type=float, default=0.5)
    p.add_argument("--q", default="0,0.5,0.8")
    p.add_argument("--methods", default="asa,asa_known,b3,prose_c2.5,prose_c1,uniform")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--output", default="results/price_dev")
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    code = hashlib.sha256(b"".join(Path(f).read_bytes() for f in (
        "tests/price.cpp", "tests/methods.hpp", "src/core.hpp", "src/unitstep.hpp", "src/baselines.hpp",
        "src/bsh_half.hpp", "src/environment.hpp"))).hexdigest()
    config = {k: getattr(a, k) for k in ("log2T", "beta", "weight", "methods")} | {"code": code}
    saved = out / "config.json"
    if saved.exists() and json.loads(saved.read_text()) != config:
        raise SystemExit(f"{out} holds a run with other settings; choose another --output")
    saved.write_text(json.dumps(config, indent=1))
    binary = (out / "price.exe").resolve()
    if not binary.exists():
        subprocess.run(["g++", "-O3", "-std=c++17", "-Isrc", "tests/price.cpp", "-o",
                        str(binary)], check=True)

    def run(task):
        q, seed = task
        path = out / f"q{q}_{seed}.csv"
        if not path.exists():
            text = subprocess.check_output([str(binary), str(seed), str(2**a.log2T), str(a.beta),
                                            str(a.weight), q, a.methods], text=True)
            part = path.with_suffix(".part")
            part.write_text(text)
            os.replace(part, path)
        return path.read_text()

    methods = a.methods.split(",")
    draws = np.random.default_rng(90).integers(a.reps, size=(5000, a.reps))
    ends = {}
    for q in a.q.split(","):
        with ThreadPoolExecutor(a.workers) as pool:
            text = "".join(pool.map(run, [(q, s) for s in range(a.first, a.first + a.reps)]))
        d = np.genfromtxt((FIELDS + "\n" + text).splitlines(), delimiter=",", names=True,
                          dtype=None, encoding="ascii")
        print(f"\nq={q}  limit {limit(a.beta, a.weight, float(q)):.3f}   scaled loss, T=2^{a.log2T}")
        for m in methods:
            x = d[d["method"] == m]
            x = x[np.lexsort((x["t"], x["seed"]))]
            line = f"  {m:14s} share {x['n'][x['t'] == 2**a.log2T].mean() / 2**a.log2T:.3f}"
            for f in ("post_loss", "ctrl_loss", "native_loss"):
                y = (x[f] * x["t"] ** (1 / a.beta)).reshape(a.reps, -1)
                ends[q, m, f] = y[:, -1]
                lo, hi = np.quantile(y[:, -1][draws].mean(1), [.025, .975])
                line += f" | {f[:4]} {y[:, -1].mean():.3f} [{lo:.3f},{hi:.3f}] auc {y[:, 4:].mean():.3f}"
            print(line)
    qs = a.q.split(",")
    base = qs[0]
    for q in qs[1:]:
        r = limit(a.beta, a.weight, float(q)) / limit(a.beta, a.weight, float(base))
        print(f"\nloss ratio q={q} over q={base}, limit predicts {r:.3f}")
        for m in methods:
            line = f"  {m:14s}"
            for f in ("post_loss", "ctrl_loss"):
                u, v = ends[q, m, f], ends[base, m, f]
                lo, hi = np.quantile(u[draws].mean(1) / v[draws].mean(1), [.025, .975])
                line += f" | {f[:4]} {u.mean() / v.mean():.3f} [{lo:.3f},{hi:.3f}]"
            print(line)


if __name__ == "__main__":
    main()
