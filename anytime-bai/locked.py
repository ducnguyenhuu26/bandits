"""Verify the frozen experiment and optionally run it from anytime-bai."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Launch all 2048 seeds")
    args = parser.parse_args()
    paths = json.loads(Path("docs/screening.lock.json").read_text())
    for name, expected in paths.items():
        content = Path(name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            raise SystemExit(f"Frozen file changed: {name}")
    print("Verified frozen sources, tests, runner and configuration.", flush=True)
    if args.run:
        output = "results/screening_full"
        subprocess.run([
            sys.executable, "run.py", "--config", "configs/screening_full.json",
            "--output", output,
        ], check=True)
        subprocess.run([sys.executable, "screening.py", output], check=True)


if __name__ == "__main__":
    main()
