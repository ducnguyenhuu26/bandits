"""Overnight queue (docs/OVERNIGHT.md). Resumable: python overnight.py [--smoke]

Runs the jobs one after another. The number of workers follows from the free
memory at the start of each job, so that the machine does not page.
"""
import argparse
import ctypes
import subprocess
import sys
import time

ASA = "asa_g0.8"
SENS = ",".join([ASA] + [f"{ASA}_{x}" for x in ("r0.25", "r4", "e1.05", "e1.3", "L2", "L32")]
                + ["asa_g0.7", "asa_g0.9"])
MAIN = f"{ASA},b3"
CAPTIONS = ",".join(f"data/nyccc/{c}.means" for c in range(893, 882, -1))
MODELS = "data/models/digits.means,data/models/cancer.means"
FIVE = f"{ASA},b3,prose_c1,prose_c2.5,bsh_half"
GUESS = ",".join([ASA] + [f"halving@{k}" for k in range(12, 21, 2)])


def beta(b, methods):
    return ["price.py", "--beta", b, "--weight", "1", "--q", "0", "--methods", methods]


def scenario(problems, methods=FIVE):
    return ["scenarios.py", "--problems", problems, "--methods", methods]


# name, command, first seed, log2T, MB per worker (2^24: four times the size at 2^22)
JOBS = [
    ("sc_captions", scenario(CAPTIONS), 95000, 12, 60),
    ("sc_models", scenario(MODELS), 95000, 13, 60),
    ("sc_guess", scenario("beta_3", GUESS), 94000, 20, 60),
    ("sc_control", scenario("cartpole,mountaincar,acrobot"), 95000, 17, 60),
    ("sens_b3", beta("3", SENS), 94000, 20, 60),
    ("sens_b1.5", beta("1.5", SENS), 94000, 20, 60),
    ("long_b3", beta("3", MAIN), 94000, 24, 450),
    ("long_b2", beta("2", MAIN), 94000, 24, 450),
    ("long_b1.5", beta("1.5", MAIN), 94000, 24, 450),
    ("long_prose_b3", beta("3", "prose_c1"), 94000, 24, 950),  # slowest, so last
]


class Memory(ctypes.Structure):
    _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("total", "free", "tp", "ap", "tv", "av", "ae")]


def free_mb():
    m = Memory()
    m.size = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.free / 2**20


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--smoke", action="store_true", help="tiny run of every job")
a = p.parse_args()
failed = []
for name, command, first, log2t, mb in JOBS:
    workers = max(1, min(4, int((free_mb() - 300) / mb)))
    out, reps = f"results/{name}", 256
    if a.smoke:
        out, reps, first = f"results/overnight_smoke/{name}", 2, 90000
        log2t = 20 if name == "sc_guess" else 10  # halving needs its whole first pool
    print(f"{time.strftime('%H:%M')} {name}: {workers} workers", flush=True)
    code = subprocess.run([sys.executable] + command + [
        "--first", str(first), "--reps", str(reps), "--log2T", str(log2t),
        "--workers", str(workers), "--output", out], stdout=subprocess.DEVNULL).returncode
    print(f"{time.strftime('%H:%M')} {name}: exit {code}", flush=True)
    if code:
        failed.append(name)
sys.exit(1 if failed else 0)
