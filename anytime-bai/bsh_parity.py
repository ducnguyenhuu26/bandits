"""BSH check: replay src/algorithms/bsh.jl (transliterated) on the C++ trace.

Julia is not required. bsh() below follows bsh.jl statement by statement
(1-based arms and brackets kept); only pull! and rand are replaced, by the
reward tape and the bracket draws recorded from the C++ port.
"""
import argparse, math, statistics, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "bsh_parity"
EXE = OUT / "bsh_parity.exe"


def bsh(n, Tmax, tape, draws):
    pulls, wins = [0] * (n + 1), [0] * (n + 1)
    mean = lambda a: wins[a] / pulls[a] if pulls[a] > 0 else -math.inf
    recommendations, pulled = [], []
    t, B, b = 1, 0, 1
    brackets, surviving, stages, stage_pulls = [None], [None], [None], [None]
    budgets, recs, means = [None], [None], [None]
    while t <= Tmax:
        if t >= B * 2 ** B:
            B += 1
            u = min(2 ** B, n)
            bracket = draws[B - 1] if u < n else list(range(1, n + 1))
            assert len(bracket) == u
            brackets.append(bracket); surviving.append(list(bracket))
            stages.append(1); stage_pulls.append(0)
            budgets.append(math.ceil(u * math.log2(u)))
            recs.append(bracket[0]); means.append(-math.inf)
        cur, surv = brackets[b], surviving[b]
        num_stages = math.ceil(math.log2(len(cur)))
        per_arm = max(1, math.floor(budgets[b] / (len(surv) * num_stages)))
        arm = surv[stage_pulls[b] % len(surv)]
        wins[arm] += tape[arm, pulls[arm]]; pulls[arm] += 1
        pulled.append(arm); stage_pulls[b] += 1
        if stage_pulls[b] >= len(surv) * per_arm:
            if len(surv) > 1:
                emp = [mean(a) for a in surv]
                med = statistics.median(emp)
                surviving[b] = [a for a, e in zip(surv, emp) if e >= med]
            stage_pulls[b] = 0; stages[b] += 1
            if len(surviving[b]) == 1 or stages[b] > num_stages:
                best = surviving[b][0]
                recs[b] = best; means[b] = mean(best)
                budgets[b] *= 2; surviving[b] = list(cur)
                stages[b] = 1; stage_pulls[b] = 0
        idx, top = 1, -math.inf
        for i in range(1, B + 1):
            if means[i] > top:
                top, idx = means[i], i
        recommendations.append(recs[idx] if top > -math.inf else None)
        b = b + 1 if b < B else 1
        t += 1
    return recommendations, pulled


def parity(case):
    seed, n, T, beta = case
    text = subprocess.run([EXE, "trace", *map(str, case)], capture_output=True,
                          text=True, check=True).stdout
    draws, actions, native, tape, count = [], [], [], {}, {}
    for line in text.splitlines():
        f = line.split()
        if f[0] == "B":
            draws.append([int(x) + 1 for x in f[1:]])
        else:
            arm = int(f[2]) + 1
            tape[arm, count.get(arm, 0)] = int(f[3])
            count[arm] = count.get(arm, 0) + 1
            actions.append(arm); native.append(int(f[4]) + 1)
    try:
        recs, pulled = bsh(n, T, tape, draws)
    except KeyError as e:
        return case, f"diverged, no reward for (arm, pull) {e}", 0
    bad = [i + 1 for i in range(T) if pulled[i] != actions[i]]
    badr = [i + 1 for i in range(T) if recs[i] is not None and recs[i] != native[i]]
    return case, f"action t={bad[0]}" if bad else f"native t={badr[0]}" if badr else "", sum(r is None for r in recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=64)
    ap.add_argument("--log2T", type=int, default=18)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["g++", "-O2", "-std=c++17", "-Isrc", "tests/bsh_parity.cpp",
                    "-o", str(EXE)], cwd=ROOT, check=True)
    cases = [(s, n, T, b) for s in range(5) for n, T in
             [(2, 300), (7, 2000), (64, 5000), (100, 20000), (1000, 20000), (65537, 65536)]
             for b in (1, 1.5, 3, 5)]
    with ThreadPoolExecutor(a.workers) as pool:
        res = list(pool.map(parity, cases))
    fail = [r for r in res if r[1]]
    print(f"parity: {len(res) - len(fail)}/{len(res)} traces identical, "
          f"{sum(c[2] for c in cases)} pulls; recommendation undefined before the "
          f"first completed run on at most {max(r[2] for r in res)} steps")
    for r in fail[:10]:
        print("  FAIL", r)
    T, beta = 2 ** a.log2T, 3
    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(lambda s: subprocess.run(
            [EXE, "sens", str(s), str(T), str(beta)], capture_output=True, text=True,
            check=True).stdout, range(84000, 84000 + a.seeds)))
    header = "seed,variant,t,discoveries,post_loss,native_regret,completions,mean_final"
    (OUT / f"sensitivity_2p{a.log2T}.csv").write_text(header + "\n" + "".join(rows))
    data = {}
    for line in "".join(rows).splitlines():
        f = line.split(",")
        data.setdefault((f[1], int(f[2])), []).append([float(x) for x in f[3:]])
    print("variant        t   disc  post*T^1/3  native*T^1/3  survivors at completion")
    for (v, t), x in data.items():
        m = [statistics.mean(c) for c in zip(*x)]
        s = t ** (1 / beta)
        print(f"{v:7} {t:8} {m[0]/t:.3f} {m[1]*s:9.3f} {m[2]*s:11.3f} {m[4]:12.2f}")
    return bool(fail)


if __name__ == "__main__":
    sys.exit(main())
