import sys; sys.path.insert(0, ".")
from stress_report import load
import numpy as np
rng = np.random.default_rng(0)
(t, x), = load("results/sc_guess").values()
a = x["asa_g0.8"][..., 1]; n = len(a); w = rng.multinomial(n, np.ones(n)/n, 10000)
print("n", n, "budgets", t)
print("asa       ", *[f"{z:.4f}" for z in a.mean(0)])
for m, v in x.items():
    if m == "asa_g0.8": continue
    for c, i in (("ctrl", 1), ("native", 2)):
        h = v[..., i]; r = h.mean(0)/a.mean(0); q = np.quantile((w@h)/(w@a), [.025, .975], axis=0)
        told = int(m.split("@")[1]); j = list(t).index(2**told); k = r.argmin()
        print(f"{m} {c:6s}", *[f"{z:.4f}" for z in h.mean(0)])
        print(f"    at its budget {r[j]:.2f} [{q[0,j]:.2f},{q[1,j]:.2f}]  at 2^20 {r[-1]:.2f} [{q[0,-1]:.2f},{q[1,-1]:.2f}]  smallest ratio {r[k]:.2f} [{q[0,k]:.2f},{q[1,k]:.2f}] at t={t[k]}  budgets with lower end<=1: {[int(z) for z in t[q[0]<=1]]}")
