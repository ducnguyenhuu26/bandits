"""Cross-check the dashboard loader on a synthetic fixture, not real data."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_nyccc import load_contest


def main():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "893.csv"
        path.write_text(
            "Rank,Caption,Funny votes,Somewhat funny votes,Unfunny votes\n"
            "1,First,2,3,5\n"
            "2,Second,0,0,0\n"
            "3,Third,3,5,0\n",
            encoding="utf-8",
        )
        means, excluded = load_contest(path)
        assert means == [0.5, 1.0]
        assert excluded == 1
    print("NYCCC synthetic loader fixture passed")


if __name__ == "__main__":
    main()
