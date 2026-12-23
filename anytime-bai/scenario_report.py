"""Paired bootstrap for the scenario runs. Captions: the contest is the unit."""
import sys; sys.path.insert(0, ".")
from stress_report import load
import numpy as np
rng = np.random.default_rng(0)
COL = {"ctrl": 1, "native": 2, "kl": 4}
def boot(a, b):  # rows = units; ratio of means b/a
    w = rng.multinomial(len(a), np.ones(len(a)) / len(a), 10000)
    lo, hi = np.quantile((w @ b) / (w @ a), [.025, .975])
    return f"{b.mean()/a.mean():.2f} [{lo:.2f},{hi:.2f}]"
def show(title, t, x):
    print(f"\n{title}  T={t[-1]} units={len(next(iter(x.values())))}")
    for c, i in COL.items():
        for m, v in x.items():
            own = v[:, -1, i]
            print(f"  {c:6s} {m:10s} share {v[:,-1,0].mean():.3f} gap {' '.join(f'{z:.4f}' for z in v[:,-4:,i].mean(0))}"
                  f" | vs ASA ctrl {boot(x['asa_g0.8'][:,-1,1], own)} | vs ASA kl {boot(x['asa_g0.8'][:,-1,4], own)}")
D = load("results/sc_captions"); k = list(D); t = D[k[0]][0]
x = {m: np.stack([D[g][1][m].mean(0) for g in k]) for m in D[k[0]][1]}
show("captions (contest means)", t, x)
print("contests where ASA ctrl beats prose_c1 native:", sum(x['asa_g0.8'][:,-1,1] < x['prose_c1'][:,-1,2]), "of", len(k),
      "| ASA kl beats prose_c1 native:", sum(x['asa_g0.8'][:,-1,4] < x['prose_c1'][:,-1,2]),
      "| ASA kl beats b3 native:", sum(x['asa_g0.8'][:,-1,4] < x['b3'][:,-1,2]))
for g, (t, x) in load("results/sc_models").items(): show(g, t, x)
