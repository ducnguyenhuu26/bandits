"""Exact means of 2^17 random comparator networks (docs/MORE_BASELINES.md)."""
import itertools

import numpy as np

for n, length in ((5, 12), (6, 20), (7, 28)):
    rng = np.random.default_rng([n, length])
    P = np.array(list(itertools.permutations(range(n))), dtype=np.int8).T
    pairs = list(itertools.combinations(range(n), 2))
    means = []
    for _ in range(2**17):
        X = [P[i] for i in range(n)]
        for k in rng.integers(len(pairs), size=length):
            i, j = pairs[k]
            X[i], X[j] = np.minimum(X[i], X[j]), np.maximum(X[i], X[j])
        ok = X[0] < X[1]
        for i in range(1, n - 1):
            ok &= X[i] < X[i + 1]
        means.append(ok.mean())
    m = np.array(means)
    with open(f"data/pairs/sort{n}.means", "w") as f:
        f.write("\n".join(f"{v:.17g}" for v in means))
    print(n, length, "perfect", (m == 1).mean(), "above .95, imperfect", ((m > .95) & (m < 1)).mean(), flush=True)
