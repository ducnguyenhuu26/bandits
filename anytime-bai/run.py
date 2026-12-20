"""Reproducible, resumable CPU experiments using independent seed shards."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def command(args: list[str]) -> None:
    subprocess.run(args, cwd=ROOT, check=True)


def executable() -> Path:
    generator = ["-G", "MinGW Makefiles"] if os.name == "nt" else []
    command([
        "cmake", "-S", ".", "-B", "build", *generator,
        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=g++",
    ])
    command(["cmake", "--build", "build", "--config", "Release", "-j", "4"])
    command(["ctest", "--test-dir", "build", "-C", "Release", "--output-on-failure"])
    return ROOT / "build" / ("bai.exe" if os.name == "nt" else "bai")


def joined(values: list) -> str:
    return ",".join(map(str, values))


def header(config: dict) -> list[str]:
    return [
        "seed", "distribution", "method", "N", "t", "readout",
        "recommended_id", "quality", "best_quality", "simple_regret",
        "discovery_gap", "screening_gap", "estimation_gap",
        "discoveries", "max_pulls", "active", "seconds", "fallback",
        "clipped", *[f"miss_{x}" for x in config["epsilon"]], "levels",
    ]


def validate_shard(path: Path, expected: int, columns: int) -> None:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))
    if len(rows) != expected or any(len(row) != columns for row in rows):
        raise RuntimeError(f"Incomplete or malformed shard: {path}")
    keys = {(row[0], row[1], row[2], row[4], row[5]) for row in rows}
    if len(keys) != expected:
        raise RuntimeError(f"Duplicate run keys in {path}")


def run_shard(task: tuple) -> Path:
    binary, config, population, label, seed, count, output = task
    path = output / f"{label}_{seed}_{count}.csv"
    expected = (
        count * len(config["methods"]) *
        len(config["checkpoints"]) * len(config["readouts"])
    )
    if path.exists():
        validate_shard(path, expected, len(header(config)))
        return path

    ours = config["ours"]
    prose = config["prose"]
    arguments = [
        str(binary), str(config["N"]), str(seed), str(count), population,
        joined(config["methods"]), joined(config["checkpoints"]),
        joined(config["readouts"]), joined(config["epsilon"]),
        str(ours["reserve"]), str(ours["gamma"]), str(ours["eta"]),
        str(ours["cap_divisor"]), str(ours["smoothing"]),
        f"{prose['beta']}:{prose['gamma']}",
    ]
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        subprocess.run(arguments, stdout=file, check=True, cwd=ROOT)
    validate_shard(temporary, expected, len(header(config)))
    temporary.replace(path)
    return path


def configurations(config: dict):
    grid = config.get("grid", {})
    if not grid:
        yield "default", config
        return
    # Vary one parameter at a time, and only run its affected method.
    for key, values in grid.items():
        section, name = key.split(".")
        for value in values:
            variant = json.loads(json.dumps(config))
            variant[section][name] = value
            variant["methods"] = [section]
            yield f"{section}_{name}_{value}", variant


def populations(config: dict):
    if config["distributions"] != ["nyccc"]:
        for name in config["distributions"]:
            yield name, name, config
        return
    manifest_path = ROOT / config["data_manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["contests"]:
        path = manifest_path.parent / entry["file"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"Data hash mismatch: {path}")
        variant = dict(config)
        variant["N"] = entry["N"]
        variant["checkpoints"] = sorted({
            max(1, int(entry["N"] * x)) for x in config["fractions"]
        })
        yield f"file:{path}", f"contest_{entry['contest']}", variant


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--replicates", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.replicates is not None:
        config["replicates"] = args.replicates
    if args.threads is not None:
        config["threads"] = args.threads
    if config["replicates"] < 1 or config["schema"] != 1:
        raise ValueError("Invalid configuration")
    binary = executable()
    source_digest = hashlib.sha256()
    for path in sorted((ROOT / "src").glob("*")):
        source_digest.update(path.name.encode())
        source_digest.update(path.read_bytes())
    identity = {
        "config": config,
        "source_sha256": source_digest.hexdigest(),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    }
    if config["distributions"] == ["nyccc"]:
        data_manifest = ROOT / config["data_manifest"]
        identity["data_manifest_sha256"] = hashlib.sha256(
            data_manifest.read_bytes()
        ).hexdigest()
    # Execution parallelism must not change a run identity.
    identity["config"] = dict(config)
    identity["config"].pop("threads", None)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    output = args.output or ROOT / "results" / f"{args.config.stem}_{key}"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    manifest = {
        **identity,
        "machine": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "python": sys.version,
        "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        "build_type": "Release",
        "reference_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "seed_scheme": "SplitMix64 arm/pull key; independent population, permutation and BSH RNG",
        "baseline_status": {"b3": "pseudocode port", "bsh": "parity pending",
                            "prose": "parity pending", "us": "tested"},
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(previous.get(k) != v for k, v in identity.items()):
            raise ValueError("Output directory belongs to a different run")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    tasks = []
    shard_size = 10
    for variant_name, variant in configurations(config):
        for population, label, population_config in populations(variant):
            for offset in range(0, config["replicates"], shard_size):
                count = min(shard_size, config["replicates"] - offset)
                tasks.append((
                    binary, population_config, population,
                    f"{variant_name}_{label}", config["base_seed"] + offset,
                    count, output,
                ))
    workers = config["threads"] or min(os.cpu_count() or 1, 8)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_shard, task) for task in tasks]
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if i == len(tasks) or i % 10 == 0:
                print(f"Completed {i}/{len(tasks)} shards", flush=True)

    combined = output / "records.csv"
    levels = output / "levels.csv"
    with combined.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as out, \
         levels.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as level_out:
        writer = csv.writer(out)
        level_writer = csv.writer(level_out)
        writer.writerow(["variant", *header(config)[:-1]])
        level_writer.writerow([
            "variant", "seed", "distribution", "method", "N", "t", "m",
            "occupancy", "promotions", "B", "A", "survival", "raw", "target",
            "pending", "perfect",
        ])
        for _, variant_config, _, label, seed, count, _ in tasks:
            path = output / f"{label}_{seed}_{count}.csv"
            with path.open(newline="", encoding="utf-8") as file:
                first_readout = variant_config["readouts"][0]
                for row in csv.reader(file):
                    # The label includes the sensitivity variant and population.
                    if row[1].startswith("file:"):
                        row[1] = label.split("contest_")[-1]
                    writer.writerow([label, *row[:-1]])
                    if row[5] == first_readout and row[-1]:
                        for level in row[-1].split(";"):
                            level_writer.writerow([label, *row[:5], *level.split(":")])
    combined.with_suffix(".tmp").replace(combined)
    levels.with_suffix(".tmp").replace(levels)
    print(f"Results: {combined}", flush=True)


if __name__ == "__main__":
    main()


