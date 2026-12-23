"""Policy search: failure rate of the recommended policy, paired bootstrap over seeds."""
from stress_report import load
import numpy as np
rng = np.random.default_rng(0)
COL = {"ctrl": 1, "native": 2, "kl": 4}
for g, (t, x) in load("results/sc_control").items():
    n = len(x["b3"]); w = rng.multinomial(n, np.ones(n) / n, 10000); late = t >= 2**10
    def diff(a, b):  # b - a, times 1000
        d = 1000 * (b - a); lo, hi = np.quantile(w @ d / n, [.025, .975]); return f"{d.mean():.3f} [{lo:.3f},{hi:.3f}]"
    print(f"\n{g} T={t[-1]} seeds={n}  failure rate times 1000; budgets 2^10, 2^13, T; mean over budgets >= 2^10; difference to ASA ctrl")
    a = x["asa_g0.8"][..., 1]
    for c, i in COL.items():
        for m, v in x.items():
            if m == "asa_g0.8" and c == "native": continue
            v_ = v[..., i]; q = [1000 * v_[:, list(t).index(s)].mean() for s in (2**10, 2**13, t[-1])]
            avg, avg_a = v_[:, late].mean(1), a[:, late].mean(1)
            print(f"  {c:6s} {m:10s} share {v[:,-1,0].mean():.3f} | {q[0]:.3f} {q[1]:.3f} {q[2]:.3f} | mean {1000*avg.mean():.3f}"
                  f" | final diff {diff(a[:,-1], v_[:,-1])} | mean diff {diff(avg_a, avg)} | exact zeros {np.mean(v_[:,-1]==0):.2f}")
