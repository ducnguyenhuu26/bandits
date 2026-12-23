"""PROSE check: C++ port vs a transliteration of src/algorithms/prose.jl.

Three implementations on the same reward tape and discovery permutation:
  cpp    frozen C++ port (tests/prose_trace.cpp)
  julia  prose_optimized() statement by statement, 1-based, incl. its binary
         searches and the in-place shortcut of lines 116-121
  clean  the definition: sort explored arms by (-LCB, id), take max UCB over
         prefixes in group order, smallest id on ties; no incremental state
Julia itself is not run.
"""
import argparse, math, random, statistics, subprocess, sys
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "prose_parity"
EXE = OUT / "prose_trace.exe"
MASK = 2**64 - 1
BETA = 10.0


def mix(x):
    x = (x + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def uniform(x):
    return (mix(x) >> 11) * 2.0**-53


def bernoulli(seed, means):
    key = mix(seed ^ 0x98BE31)
    return lambda arm, c: int(uniform(key ^ (((arm - 1) << 32) | c)) < means[arm - 1])


def gaussian(seed, means):
    return lambda arm, c: means[arm - 1] + random.Random(f"{seed}/{arm}/{c}").gauss(0, 1)


def julia(order, Tmax, reward, stats, fixed=False):
    """arms are tuples (idx, ucb, lcb); lists are 1-based via index - 1."""
    by_lcb, by_ucb = (lambda x: (-x[2], x[0])), (lambda x: (-x[1], x[0]))
    first = lambda v, x, by: bisect_left(v, by(x), key=by) + 1
    n = len(order)
    pulls, total = [0] * (n + 1), [0] * (n + 1)
    explored, diff, Zs, J = [], [], [0], 1
    recos, pulled = [], []

    def delete(v, pos, what):
        if pos > len(v):
            raise IndexError(what)          # Julia: BoundsError
        return v.pop(pos - 1)

    for t in range(1, Tmax + 1):
        Jmax = math.ceil(math.log2(t + 1))
        if J > Jmax:
            J = 1
        Z = math.floor(t ** (J / Jmax))
        if Z > len(explored) and len(explored) < n:
            new = (order[len(explored)], math.inf, -math.inf)
            explored.insert(first(explored, new, by_lcb) - 1, new)
        Z = min(Z, len(explored))
        if len(Zs) < J:
            Zs.append(Zs[-1])
        if len(diff) < J:
            diff.append([])
        old = Zs[J - 1]
        if Z > old:
            Zs[J - 1] = Z
            for pos in range(old + 1, Z + 1):
                arm = explored[pos - 1]
                diff[J - 1].insert(first(diff[J - 1], arm, by_ucb) - 1, arm)
            for pos in range(old + 1, Z + 1):
                arm = explored[pos - 1]
                for j in range(J + 1, len(diff) + 1):
                    Zs[j - 1] = max(Zs[j - 1], Zs[j - 2])
                    if pos <= Zs[j - 1]:
                        d = diff[j - 1]
                        i = first(d, arm, by_ucb)
                        if i <= len(d) and d[i - 1][0] == arm[0]:
                            d.pop(i - 1)
        best, bj = None, 0
        for j in range(1, J + 1):
            if diff[j - 1] and diff[j - 1][0][1] > (best[1] if best else -math.inf):
                best, bj = diff[j - 1][0], j
        if best is None:
            raise RuntimeError("No arm found to pull")
        idx = best[0]
        stats["step"] = t
        total[idx] += reward(idx, pulls[idx]); pulls[idx] += 1
        pulled.append(idx)
        m, r = total[idx] / pulls[idx], math.sqrt(BETA / pulls[idx])
        new = (idx, m + r, m - r)
        pos = first(explored, best, by_lcb)
        if pos > len(explored):
            raise IndexError("explored")
        if explored[pos - 1][0] != idx:
            stats["wrong_arm"] += 1         # binary search hit another arm
        # fixed: compare (-LCB, id) instead of LCB alone (one-line repair)
        stay = ((pos == len(explored) or by_lcb(new) <= by_lcb(explored[pos]))
                and (pos == 1 or by_lcb(new) >= by_lcb(explored[pos - 2]))) if fixed else (
                (pos == len(explored) or new[2] >= explored[pos][2])
                and (pos == 1 or new[2] <= explored[pos - 2][2]))
        if stay:
            if ((pos < len(explored) and by_lcb(new) > by_lcb(explored[pos]))
                    or (pos > 1 and by_lcb(new) < by_lcb(explored[pos - 2]))):
                stats["unsorted"] += 1      # tie kept out of id order
                stats.setdefault("first_unsorted", t)
            explored[pos - 1] = new
            target = bj
        else:
            explored.pop(pos - 1)
            np = first(explored, new, by_lcb)
            explored.insert(np - 1, new)
            target = 0
            for j in range(1, len(Zs) + 1):
                if np <= Zs[j - 1] and (j == 1 or np > Zs[j - 2]):
                    target = j
                    break
        if target == bj and new[1] >= best[1]:
            diff[bj - 1][0] = new
        else:
            ins = new
            diff[bj - 1].pop(0)
            j = target
            if j == 0:
                raise IndexError("target_j = 0")
            while j < bj:
                d = diff[j - 1]
                d.insert(first(d, ins, by_ucb) - 1, ins)
                ins = explored[Zs[j - 1]]
                delete(d, first(d, ins, by_ucb), "diff_sets")
                j += 1
            while j > bj:
                d = diff[j - 1]
                d.insert(first(d, ins, by_ucb) - 1, ins)
                ins = explored[Zs[j - 2] - 1]
                delete(d, first(d, ins, by_ucb), "diff_sets")
                j -= 1
            d = diff[bj - 1]
            d.insert(first(d, ins, by_ucb) - 1, ins)
        recos.append(explored[0][0])
        J += 1
    stats["duplicates"] = len(explored) - len({x[0] for x in explored})
    return pulled, recos, pulls, total


def clean(order, Tmax, reward):
    n = len(order)
    pulls, total = [0] * (n + 1), [0] * (n + 1)
    bound, seen, Zs, J = {}, 0, [], 1
    pulled, recos, ranked = [], [], []
    for t in range(1, Tmax + 1):
        Jmax = math.ceil(math.log2(t + 1))
        J = 1 if J > Jmax else J
        Z = math.floor(t ** (J / Jmax))
        if Z > seen and seen < n:
            bound[order[seen]] = (-math.inf, math.inf)
            seen += 1
            ranked = sorted(bound, key=lambda a: (-bound[a][0], a))
        if len(Zs) < J:
            Zs.append(Zs[-1] if Zs else 0)
        Zs[J - 1] = max(Zs[J - 1], min(Z, seen))
        for j in range(1, len(Zs)):
            Zs[j] = max(Zs[j], Zs[j - 1])
        arm, prev = None, 0
        for z in Zs[:J]:
            if z > prev:
                c = min(ranked[prev:z], key=lambda a: (-bound[a][1], a))
                if arm is None or bound[c][1] > bound[arm][1]:
                    arm = c
            prev = z
        total[arm] += reward(arm, pulls[arm]); pulls[arm] += 1
        m, r = total[arm] / pulls[arm], math.sqrt(BETA / pulls[arm])
        bound[arm] = (m - r, m + r)
        ranked = sorted(bound, key=lambda a: (-bound[a][0], a))
        pulled.append(arm); recos.append(ranked[0])
        J += 1
    return pulled, recos


def diverge(a, b):
    """First step at which pulls or recommendations differ; 0 if identical."""
    return next((i + 1 for i in range(min(len(a[0]), len(b[0])))
                 if (a[0][i], a[1][i]) != (b[0][i], b[1][i])), 0)


def trace(seed, n, T, b):
    out = subprocess.run([EXE, *map(str, (seed, n, T, b))], capture_output=True,
                         text=True, check=True).stdout.splitlines()
    order = [int(x) + 1 for x in out[0].split()[1:]]
    means = [float(x) for x in out[1].split()[1:]]
    steps = [tuple(map(int, line.split())) for line in out[2:]]
    return order, means, ([s[0] + 1 for s in steps], [s[2] + 1 for s in steps]), steps


def case(args):
    kind, seed, n, T, b = args
    order, means, cpp, steps = trace(seed, n, T, b)
    res = dict(kind=kind, seed=seed, n=n, T=T, b=b)
    stats = dict(unsorted=0, wrong_arm=0)
    if kind == "gauss":                     # no ties: julia vs clean only
        rew = gaussian(seed, means)
        res["julia_clean"] = diverge(julia(order, T, rew, stats)[:2], clean(order, T, rew))
        return {**res, **stats}
    rew = bernoulli(seed, means)
    if kind == "bern":
        res["cpp_clean"] = diverge(cpp, clean(order, T, rew))
    res["fixed_cpp"] = diverge(julia(order, T, rew, dict(unsorted=0, wrong_arm=0), True)[:2], cpp)
    res["first_error"] = 0
    try:
        jl = julia(order, T, rew, stats)
        res["julia_cpp"] = diverge(jl[:2], cpp)
    except (IndexError, RuntimeError) as e:
        res["error"] = f"{type(e).__name__}: {e}"
        res["first_error"] = stats["step"]
    return {**res, **stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--log2T", type=int, default=14)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["g++", "-O2", "-std=c++17", "-Isrc", "tests/prose_trace.cpp",
                    "-o", str(EXE)], cwd=ROOT, check=True)
    small = [(s, n, T, b) for s in range(5) for n, T in
             [(2, 300), (7, 1000), (64, 3000), (1000, 3000), (4001, 4000)] for b in (1, 1.5, 3, 5)]
    T = 2**a.log2T
    cases = ([("gauss", *c) for c in small] + [("bern", *c) for c in small]
             + [("large", 84000 + s, T + 1, T, 3) for s in range(a.seeds)])
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(case, cases, chunksize=2))
    g = [r for r in res if r["kind"] == "gauss"]
    b = [r for r in res if r["kind"] == "bern"]
    big = [r for r in res if r["kind"] == "large"]
    count = lambda rows, key: f"{sum(r.get(key) == 0 for r in rows)}/{len(rows)}"
    print("Gaussian  julia == clean:", count(g, "julia_clean"))
    print("Bernoulli cpp == clean:  ", count(b, "cpp_clean"))
    for name, rows in (("small", b), ("large", big)):
        print(f"Bernoulli {name} julia == cpp:", count(rows, "julia_cpp"),
              "| errors", sum("error" in r for r in rows),
              "| traces with a tie left unsorted", sum(r["unsorted"] > 0 for r in rows),
              "| with a wrong-arm search", sum(r["wrong_arm"] > 0 for r in rows),
              "| first divergence", sorted(r["julia_cpp"] for r in rows if r.get("julia_cpp"))[:5])
    print("errors:", sorted({r["error"] for r in res if "error" in r}))
    print("julia with one-line tie repair == cpp:", count(b + big, "fixed_cpp"))
    print("no unsorted tie => julia == cpp:",
          count([r for r in b + big if not r["unsorted"]], "julia_cpp"))
    e = sorted(r["first_error"] for r in b + big if "error" in r)
    print("step of the error: median", statistics.median(e), "max", e[-1])


if __name__ == "__main__":
    main()
