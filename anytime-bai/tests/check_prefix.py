"""Check prefix and readout invariance on the production executable."""

import csv
from pathlib import Path
import subprocess
import sys


def run(binary, checkpoints, readouts):
    args = [
        str(binary), "256", "31", "2", "mixture",
        "us,bsh,b3,prose,ours", checkpoints, readouts,
        "0.01,0.05,0.1", "1", str(2 / 3), "1.125", "3", "0.5", "10:0",
    ]
    text = subprocess.check_output(args, text=True)
    result = {}
    for row in csv.reader(text.splitlines()):
        key = tuple(row[i] for i in (0, 1, 2, 4, 5))
        # Timing is expected to differ between independent runs.
        result[key] = row[:16] + row[17:]
    return result


def main():
    binary = Path(sys.argv[1]).resolve()
    short = run(binary, "1,4,10,32,64", "native")
    long = run(binary, "1,2,4,7,10,16,32,64,128,256", "native,controlled,shared_eb")
    for key, row in short.items():
        assert row == long[key], key
    print("Prefix and readout invariance passed for all five methods")


if __name__ == "__main__":
    main()
