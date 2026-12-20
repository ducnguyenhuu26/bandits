"""Compare independent Python and C++ trajectories, including recommendations."""

import csv
from pathlib import Path
import subprocess
import sys

from reference import Reference


def main():
    binary = Path(sys.argv[1]).resolve()
    traces = []
    for seed in range(20):
        output = subprocess.check_output([str(binary), str(seed), "512"], text=True)
        rows = list(csv.reader(output.splitlines()))
        reference = Reference(512)
        actions = []
        for t, row in enumerate(rows, 1):
            arm, reward, recommendation = map(int, row)
            expected = reference.action()
            assert arm == expected, (seed, t, arm, expected)
            reference.observe(arm, reward)
            expected = reference.recommend()
            assert recommendation == expected, (seed, t, recommendation, expected)
            actions.append(arm)
        traces.append(tuple(actions))
    assert len(set(traces)) > 1, "No evidence-dependent scheduling"
    print("20 Python/C++ adaptive traces matched (10,240 pulls)")


if __name__ == "__main__":
    main()
