"""Reservoirs outside the assumptions (docs/EXPERIMENT_SCENARIOS.md, S6). Resumable."""
import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--first", type=int, default=90000)
p.add_argument("--reps", type=int, default=64)
p.add_argument("--log2T", type=int, default=18)
p.add_argument("--reservoirs", default="scaled_0.9,scaled_0.5,uniform,mixture")
p.add_argument("--methods", default="asa,b3,prose_c2.5,prose_c1,bsh_half,uniform,halving")
p.add_argument("--workers", type=int, default=3)
p.add_argument("--output", required=True)
a = p.parse_args()
out = Path(a.output)
out.mkdir(parents=True, exist_ok=True)
code = hashlib.sha256(b"".join(Path(f).read_bytes() for f in (
    "tests/stress.cpp", "tests/methods.hpp", "src/core.hpp", "src/unitstep.hpp",
    "src/baselines.hpp", "src/bsh_half.hpp", "src/environment.hpp"))).hexdigest()
config = {"log2T": a.log2T, "methods": a.methods, "code": code}
saved = out / "config.json"
if saved.exists() and json.loads(saved.read_text()) != config:
    raise SystemExit(f"{out} holds a run with other settings; choose another --output")
saved.write_text(json.dumps(config, indent=1))
binary = (out / "stress.exe").resolve()
if not binary.exists():
    subprocess.run(["g++", "-O3", "-std=c++17", "-Isrc", "tests/stress.cpp", "-o", str(binary)],
                   check=True)


def run(task):
    kind, seed = task
    path = out / f"{kind}_{seed}.csv"
    if not path.exists():
        text = subprocess.check_output([str(binary), str(seed), str(2**a.log2T), kind, a.methods],
                                       text=True)
        path.with_suffix(".part").write_text(text)
        os.replace(path.with_suffix(".part"), path)


tasks = [(k, s) for k in a.reservoirs.split(",") for s in range(a.first, a.first + a.reps)]
with ThreadPoolExecutor(a.workers) as pool:
    list(pool.map(run, tasks))
