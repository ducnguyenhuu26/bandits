"""Runner for tests/scenarios.cpp (docs/SCENARIOS.md). Resumable, one file per problem and seed."""
import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--first", type=int, default=90000)
p.add_argument("--reps", type=int, default=32)
p.add_argument("--log2T", type=int, required=True)
p.add_argument("--problems", required=True, help="comma-separated names or .means files")
p.add_argument("--methods", default="asa_g0.8,b3,prose_c1,prose_c2.5,bsh_half")
p.add_argument("--workers", type=int, default=3)
p.add_argument("--output", required=True)
p.add_argument("--more", action="store_true", help="baselines of tests/more_methods.hpp")
a = p.parse_args()
out = Path(a.output)
out.mkdir(parents=True, exist_ok=True)
files = [f"tests/{f}" for f in ("scenarios.cpp", "control.hpp", "methods.hpp")] + [
    f"src/{f}.hpp" for f in ("core", "unitstep", "baselines", "bsh_half", "environment")]
if a.more:
    files += ["tests/more_methods.hpp", "tests/scenarios2.cpp"]
data = [f for f in a.problems.split(",") if f.endswith(".means")]
code = hashlib.sha256(b"".join(Path(f).read_bytes() for f in files + data)).hexdigest()
config = {"log2T": a.log2T, "problems": a.problems, "methods": a.methods, "code": code}
saved = out / "config.json"
if saved.exists() and json.loads(saved.read_text()) != config:
    raise SystemExit(f"{out} holds a run with other settings; choose another --output")
saved.write_text(json.dumps(config, indent=1))
binary = (out / "scenarios.exe").resolve()
if not binary.exists():
    subprocess.run(["g++", "-O3", "-std=c++17", "-Isrc", "-Itests", f"tests/scenarios{'2' if a.more else ''}.cpp",
                    "-o", str(binary)], check=True)


def run(task):
    problem, seed = task
    path = out / f"{Path(problem).stem if problem.endswith('.means') else problem}_{seed}.csv"
    if not path.exists():
        text = subprocess.check_output([str(binary), str(seed), str(2**a.log2T), problem, a.methods],
                                       text=True)
        path.with_suffix(".part").write_text(text)
        os.replace(path.with_suffix(".part"), path)


tasks = [(k, s) for k in a.problems.split(",") for s in range(a.first, a.first + a.reps)]
with ThreadPoolExecutor(a.workers) as pool:
    list(pool.map(run, tasks))
