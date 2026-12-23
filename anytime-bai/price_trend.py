"""Trend in T of the price-of-discovery pilot: python price_trend.py <folder>"""
import sys
from pathlib import Path

import numpy as np

out, qs = Path(sys.argv[1]), ("0", "0.5", "0.8")
rows = {}
for q in qs:
    for f in out.glob(f"q{q}_*.csv"):
        for line in f.read_text().split():
            s, m, t, n, _, post, ctrl, *_ = line.split(",")
            rows.setdefault((m, int(t), q), {})[s] = (int(n) / int(t), float(post), float(ctrl))
draws = np.random.default_rng(90)
for m in dict.fromkeys(k[0] for k in rows):
    print(m)
    for t in sorted({k[1] for k in rows if k[1] >= 4096}):
        if any((m, t, q) not in rows for q in qs):
            continue
        seeds = sorted(set.intersection(*(set(rows[m, t, q]) for q in qs)))
        x = np.array([[rows[m, t, q][s] for s in seeds] for q in qs])  # q, seed, field
        b = x[:, draws.integers(len(seeds), size=(2000, len(seeds)))].mean(2)
        text = f"  T={t:8d} seeds {len(seeds)} share " + " ".join(f"{v:.3f}" for v in x[:, :, 0].mean(1))
        for j, name in ((1, "post"), (2, "ctrl")):
            v = x[:, :, j].mean(1) * t ** (1 / 3)
            text += f" | {name} " + " ".join(f"{z:.2f}" for z in v)
            for i in (1, 2):
                lo, hi = np.quantile(b[i, :, j] / b[0, :, j], [.025, .975])
                text += f"  r{qs[i]}={v[i] / v[0]:.2f}[{lo:.2f},{hi:.2f}]"
        print(text)
