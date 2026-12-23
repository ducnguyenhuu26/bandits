"""Post hoc external baselines, paired with the frozen confirmatory records.

Runs tests/external.cpp on the confirmatory seeds (92000-92255, T = 2^22),
merges with the frozen records and reuses constant.analyze, so deltas are
method - ours on the same tapes. Frozen files are only read.
"""
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import constant

OUT = Path("results/external")
OURS = "hybrid_learned_8_f"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--methods", default="bsh_half")
    p.add_argument("--betas", default="3,5,2,1.5")
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    binary = (OUT / "external_dev.exe").resolve()
    for beta in a.betas.split(","):
        out = OUT / f"b{beta}_{a.methods.replace(',', '_')}"
        out.mkdir(parents=True, exist_ok=True)
        tasks = [(binary, s, 2**22, beta, a.methods) for s in range(92000, 92256)]
        with ThreadPoolExecutor(a.workers) as pool:
            text = "".join(pool.map(constant.run, tasks))
        (out / "native.csv").write_text(constant.FIELDS + ",native_regret\n" + text)
        new = "".join(line.rsplit(",", 1)[0] + "\n" for line in text.splitlines())
        frozen = Path(f"results/constant_confirm_b{beta}_confirm/records.csv").read_text()
        (out / "records.csv").write_text(frozen.rstrip("\n") + "\n" + new)
        constant.analyze(out / "records.csv", out, float(beta), 92000, 256, OURS)


if __name__ == "__main__":
    main()
