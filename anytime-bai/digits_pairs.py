"""Means of 8192 random ridge classifiers on each pair of classes (docs/MORE_BASELINES.md).

python digits_pairs.py <part> <parts> [MNIST | FashionMNIST | KMNIST]
"""
import gzip
import itertools
import sys
from pathlib import Path

import numpy as np

out = Path("data/pairs")
out.mkdir(parents=True, exist_ok=True)
# The four files of torchvision.datasets.<name>("data/mnist", download=True)
name = sys.argv[3] if len(sys.argv) > 3 else "MNIST"
raw = [np.frombuffer(gzip.open(f"data/mnist/{name}/raw/{f}.gz").read(), np.uint8) for f in (
    "train-images-idx3-ubyte", "t10k-images-idx3-ubyte", "train-labels-idx1-ubyte", "t10k-labels-idx1-ubyte")]
X = np.concatenate([r[16:].reshape(-1, 784) for r in raw[:2]])
y = np.concatenate([r[8:] for r in raw[2:]])
part, parts = (int(v) for v in sys.argv[1:3])
for a, b in list(itertools.combinations(range(10), 2))[part::parts]:
    path = out / f"{name.lower()}{a}{b}.means"
    if path.exists():
        continue
    rng = np.random.default_rng([a, b])
    rows = rng.permutation(np.flatnonzero((y == a) | (y == b)))
    F = np.ascontiguousarray((X[rows].T / np.float32(255)))  # pixel by image
    s = np.where(y[rows] == a, 1, -1).astype(np.float32)
    live = np.flatnonzero(F[:, :4000].std(1) > 0)
    means = []
    for _ in range(8192):
        d, n = (int(2 ** rng.uniform(lo, hi)) for lo, hi in ((2, 8), (4, np.log2(4000))))
        Z, r = F[rng.choice(live, d, replace=False)], rng.integers(4000, size=n)
        A, t = Z[:, r], s[r]
        m, c = A.mean(1), t.mean()
        A = A - m[:, None]
        w = np.linalg.solve(A @ A.T + 10 ** rng.uniform(-2, 3) * np.eye(d, dtype=np.float32), A @ (t - c))
        means.append(np.mean((w @ Z[:, 4000:] + c - w @ m > 0) == (s[4000:] > 0)))
    path.write_text("\n".join(f"{v:.17g}" for v in means))
    print(a, b, len(rows) - 4000, f"best {max(means):.5f} median {np.median(means):.3f}", flush=True)
