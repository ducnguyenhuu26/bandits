"""Prepare frozen NYCCC populations from locally downloaded dashboard CSVs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import random


def normalized(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def load_contest(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = {normalized(name): name for name in reader.fieldnames or []}

        def get(*aliases):
            for alias in aliases:
                if alias in fields:
                    return fields[alias]
            raise ValueError(f"Missing column {aliases} in {path}")

        identifier = get("captionid", "id", "rank", "caption")
        caption_field = get("caption")
        funny = get("funnyvotes", "funny")
        somewhat = get("somewhatfunnyvotes", "somewhatfunny")
        unfunny = get("unfunnyvotes", "unfunny", "notfunny")
        seen = set()
        captions = set()
        means = []
        zeros = 0  # captions without a rating or without text
        for row in reader:
            arm = row[identifier]
            caption = row[caption_field].strip()
            if arm in seen:
                raise ValueError(f"Duplicate arm ID: {arm}")
            seen.add(arm)
            if not caption:
                zeros += 1
                continue
            if caption in captions:
                raise ValueError(f"Duplicate caption: {arm}")
            captions.add(caption)
            f, s, u = (int(row[field]) for field in (funny, somewhat, unfunny))
            if min(f, s, u) < 0:
                raise ValueError("Negative ratings")
            total = f + s + u
            if total == 0:
                zeros += 1
                continue
            means.append((f + s) / total)
        return means, zeros


def prepare(source, output, minimum=1000, count=11):
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    for contest in range(893, 0, -1):
        path = source / f"{contest}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}; cannot determine nearest eligible lower contest."
            )
        means, zeros = load_contest(path)
        if len(means) < minimum:
            if contest == 893:
                raise ValueError("Contest 893 is not eligible after preprocessing")
            continue
        # Dashboard rows are ranked by quality. Randomize labels before saving
        # so a deterministic policy tie cannot exploit the dashboard ranking.
        random.Random(contest ^ 0xB41).shuffle(means)
        name = f"{contest}.means"
        data = "".join(f"{mean:.17g}\n" for mean in means).encode("ascii")
        (output / name).write_bytes(data)
        entries.append({
            "contest": contest, "N": len(means), "excluded_zero": zeros,
            "file": name, "sha256": hashlib.sha256(data).hexdigest(),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
        if len(entries) == count:
            break
    if len(entries) != count:
        raise ValueError("Insufficient eligible contests")
    manifest = {"contests": entries, "reward": "simulated Bernoulli"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if entries[0]["N"] != 5513:
        print(f"WARNING: Contest 893 has {entries[0]['N']} arms; expected 5513.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)

