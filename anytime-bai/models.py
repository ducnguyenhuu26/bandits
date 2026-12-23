"""Populations for the model-selection scenario: accuracies of random small models.

python models.py <output folder>. Each arm is one trained classifier with random
type, hyperparameters, training subset and feature subset. Its mean is its accuracy
on the held-out half, so a pull (one random held-out example, correct or not) is a
Bernoulli draw with exactly this mean. Data ship with scikit-learn.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.linear_model import RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
COUNT = 8192


def draw(rng):
    kind = rng.integers(5)
    if kind == 0:
        return DecisionTreeClassifier(max_depth=int(rng.integers(2, 16)),
                                      random_state=int(rng.integers(2**31)))
    if kind == 1:
        return KNeighborsClassifier(int(rng.integers(1, 16)), algorithm="brute")
    if kind == 2:
        return RidgeClassifier(alpha=10 ** rng.uniform(-3, 4))
    if kind == 3:
        return GaussianNB(var_smoothing=10 ** rng.uniform(-9, 0))
    return SVC(C=10 ** rng.uniform(-2, 3), gamma=10 ** rng.uniform(-4, 0))


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
info = {}
for name, load in (("digits", load_digits), ("cancer", load_breast_cancer)):
    x, y = load(return_X_y=True)
    rng = np.random.default_rng(20261222)
    order = rng.permutation(len(x))
    a, b = order[:len(x) // 2], order[len(x) // 2:]
    x = (x - x[a].mean(0)) / (x[a].std(0) + 1e-9)
    means = []
    while len(means) < COUNT:
        rows = rng.choice(a, int(rng.integers(30, min(len(a), 400) + 1)), replace=False)
        cols = rng.choice(x.shape[1], int(rng.integers(2, x.shape[1] + 1)), replace=False)
        if len(np.unique(y[rows])) < 2:
            continue
        model = draw(rng).fit(x[np.ix_(rows, cols)], y[rows])
        means.append(float((model.predict(x[np.ix_(b, cols)]) == y[b]).mean()))
    (out / f"{name}.means").write_text("".join(f"{m:.17g}\n" for m in means))
    s = np.sort(means)[::-1]
    info[name] = {"N": COUNT, "held_out": len(b), "best": s[0], "tenth": s[9], "median": s[COUNT // 2]}
(out / "manifest.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
