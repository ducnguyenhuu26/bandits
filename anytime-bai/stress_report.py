"""Report for stress.py: python stress_report.py <folder> [--col ctrl] [--ref asa_g0.8] [--level .95]

Per reservoir and method: mean gap at 2^12, 2^16 and the last budget, the ratio of
the mean gap to that of the reference at the last budget, and the geometric mean of
this ratio over budgets t >= 2^10. Intervals: paired whole-seed bootstrap.
"""
import argparse
import re
from pathlib import Path

import numpy as np

COLS = {"ctrl": 5, "native": 6, "cautious": 7, "kl": 8}


def load(folder):
    """{reservoir: (budgets, {method: array seeds x budgets x (share, 4 gaps)})}"""
    raw = {}
    for f in sorted(Path(folder).glob("*_*.csv")):
        group = re.fullmatch(r"(.+)_(\d+)", f.stem)[1]
        for line in f.read_text().split():
            v = line.split(",")
            raw.setdefault(group, {}).setdefault(v[1], {}).setdefault(int(v[0]), {})[int(v[2])] = \
                [int(v[3]) / int(v[2])] + [float(z) for z in v[5:9]]
    out = {}
    for g, ms in raw.items():
        seeds = sorted(set.intersection(*(set(m) for m in ms.values())))
        t = sorted(next(iter(ms.values()))[seeds[0]])
        out[g] = np.array(t), {m: np.array([[r[s][b] for b in t] for s in seeds])
                               for m, r in ms.items()}
    return out


def ratio(x, y, t, level):
    """(last, geometric) ratios of mean gaps x / y, each as (value, lo, hi)."""
    n = len(x)
    w = np.random.default_rng(90).multinomial(n, np.full(n, 1 / n), size=5000) / n
    keep = t >= 1024
    res = []
    for f in (lambda r: r[..., -1], lambda r: np.exp(np.log(r[..., keep]).mean(-1))):
        lo, hi = np.quantile(f((w @ x) / (w @ y)), [(1 - level) / 2, (1 + level) / 2])
        res.append((float(f(x.mean(0) / y.mean(0))), lo, hi))
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--col", default="ctrl", choices=COLS)
    p.add_argument("--ref", default="asa_g0.8")
    p.add_argument("--level", type=float, default=.95)
    a = p.parse_args()
    c = COLS[a.col] - 4
    for g, (t, x) in load(a.folder).items():
        n = len(x[a.ref])
        print(f"\n{g}: {n} seeds, T = 2^{int(np.log2(t[-1]))}, {a.col}, ratios to {a.ref}")
        for m, v in x.items():
            mean = v[..., c].mean(0)
            line = f"  {m:12s} share {v[:, -1, 0].mean():.3f} gap " + " ".join(
                f"{mean[t == b][0]:.2e}" for b in (2**12, 2**16, t[-1]))
            for name, (r, lo, hi) in zip(("last", "geo"), ratio(v[..., c], x[a.ref][..., c], t, a.level)):
                line += f" | {name} {r:.2f} [{lo:.2f},{hi:.2f}]"
            print(line)
