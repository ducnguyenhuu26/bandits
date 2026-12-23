"""PROSE sensitivity to its confidence constant and id tie-break (dev seeds)."""
import argparse, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from pathlib import Path
EXE = Path("results/external/external_dev.exe").resolve()
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--beta", default="3"); p.add_argument("--log2T", type=int, default=17)
p.add_argument("--seeds", type=int, default=64); p.add_argument("--workers", type=int, default=5)
p.add_argument("--methods", default="prose,prose_perm,prose_c5,prose_c2.5,prose_c1,prose_c0.5,prose_c0.25,prose_c0.1")
a = p.parse_args()
with ThreadPoolExecutor(a.workers) as pool:
    text = "".join(pool.map(lambda s: subprocess.check_output(
        [EXE, str(s), str(2**a.log2T), a.beta, a.methods], text=True), range(90000, 90000 + a.seeds)))
open(f"results/external/prose_sens_b{a.beta}_2p{a.log2T}.csv", "w").write(text)
v = {}
for line in text.splitlines():
    f = line.split(",")
    t = int(f[2])
    if t >= 1024:
        v.setdefault(f[1], {}).setdefault(int(f[0]), []).append(
            [float(f[5]) * t ** (1 / float(a.beta)), float(f[8]) * t ** (1 / float(a.beta))])
draw = np.random.default_rng(1).integers(a.seeds, size=(5000, a.seeds))
base = np.array([v["prose"][s] for s in sorted(v["prose"])])
print("beta", a.beta, "T 2^", a.log2T, "| AUC post, delta vs prose [95% CI] | terminal post | terminal native")
for m in v:
    x = np.array([v[m][s] for s in sorted(v[m])])
    d = (x - base)[:, :, 0].mean(1)
    lo, hi = np.quantile(d[draw].mean(1), [.025, .975])
    print(f"{m:12} {x[:,:,0].mean():.3f} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  {x[:,-1,0].mean():.3f}  {x[:,-1,1].mean():.3f}")
