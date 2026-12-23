# Anytime BAI: adaptive survival allocation

## Research question

In data-poor best-arm identification, can a policy adapt the rate at which it
discovers candidates and promotes existing candidates to greater evidence depth
using only observations, without a known population prior or stopping budget?

The primary outcome is **finite-population simple regret** at every stopping
budget. The main comparison uses native readouts, supplemented by a common
Beta(1,1) posterior readout to isolate the effect of sampling. Decompose regret
into discovery, screening and estimation gaps. The experiments are an empirical
test of adaptive allocation, not evidence of a proved global optimum.

The implementation follows the handoff in `docs/METHOD.md`, including the
dyadic exact-score histograms, best-vs-worst promotion, cumulative survival
counters, frozen discovery snapshots, reserve term, flow and budget caps, and
empirical-Bayes recommendation. No policy gets the horizon or true arm means.
Only the explicit known-moment reference receives the synthetic law.

## Build and run

Requirements: CMake >= 3.16, GNU C++17, Python >= 3.10. NumPy is needed only
for analysis; the simulation and tests otherwise use standard libraries.
On Windows, the runner expects MinGW g++ and mingw32-make on PATH.
The parent Julia repository is a read-only reference, not a runtime dependency.

From this directory:

```powershell
python run.py --config configs/smoke.json
python run.py --config configs/pilot.json
python run.py --config configs/main.json
```

The final command runs the full paper grid (approximately 6.7 billion pulls).
Use `--threads 4` or another explicit worker limit for parallel CPU runs.
The runner parallelizes independent seed shards, writes each shard atomically,
validates row counts and unique keys, and resumes finished shards when the same
configuration and source identity are supplied. Set `--output` to choose a
specific run directory, or allow the content-derived default.

To analyze a completed run:

```powershell
python analysis.py results/<run-id>/records.csv
```

This writes per-budget and normalized log-budget AUC mean regret, paired
differences (ours minus competitor; negative favors ours) and bootstrap 95%
confidence intervals. Baselines that have not passed parity must not be used
as validated paper claims.

## Structure

- `src/core.hpp`: arm statistics, policy interface, deterministic randomness.
- `src/adaptive.hpp`: exact histogram implementation of the proposed method and
  allocation/readout ablations.
- `src/baselines.hpp`: US (in core), B3, BSH and PROSE.
- `src/environment.hpp`: population generation, shared arm-indexed rewards.
- `src/main.cpp`: evaluator and CPU simulation executable.
- `run.py`: build, configuration, seed sharding, resume, manifests and tidy logs.
- `analysis.py`: paired analysis.
- `tests/`: hand trace, accounting invariants, independent Python reference,
  prefix checks and loader fixture.
- `docs/`: original research contract and implementation/validation notes.
- `configs/`: original frozen settings; no parameter tuning on pilot seeds.

## Data protocol

The NYCCC population uses simulated Bernoulli rewards, not chronological raw
vote replay. Obtain the contest dashboard CSV files manually from
https://nextml.github.io/caption-contest-data/ (academic use). Contest 893 is
available at https://nextml.github.io/caption-contest-data/summaries/893.csv .
Download lower contests in decreasing order, naming them `893.csv`,
`892.csv`, etc. The loader rejects missing intervening contests so the nearest
ten eligible lower contests are selected rather than silently skipped.

```powershell
python prepare_nyccc.py path/to/raw-csv data/nyccc
python run.py --config configs/nyccc.json
```

The loader checks IDs and counts, excludes zero-vote captions, and hashes
populations and input files. Actual data ingestion has not yet been verified;
CSV header aliases may need adjustment against the real downloadable files.

## Implementation notes

- Each potential reward is keyed by instance seed, arm id, and the zero-based
  within-arm pull count. The population, discovery permutation, and bracket RNG
  use separate keys. C++ standard library distributions/shuffle may differ
  across implementations; reproducibility is within a pinned toolchain.
- The adaptive native readout uses the oldest arm in each maximal success bin,
  then the smallest id across row representatives. Controlled readout uses the
  smallest id among equal scores. US native resolves ties by discovery order.
- B3 uses ternary comparisons, capacity checks, deferment and top-down sweeps.
  Partial lifts count at the destination for native readout only.
- PROSE uses an augmented rank treap for LCB ordering and UCB range maxima
  rather than maintaining duplicate sorted vectors. Group priority follows the
  upstream differential-set order. BSH preserves replacement draws, median ties
  and shared empirical statistics. BSH matches a Python transliteration of
  bsh.jl on Bernoulli tapes (docs/BSH_PARITY.md); PROSE is still unverified.
  Neither has been run against Julia itself.
- `empirical_readout` changes only readout; `known_moments`, `fixed_beta13`,
  `no_reserve`, `local_triple`, `naive_survival` and two theory modes are
  distinct implementations. See docs/EXPERIMENTS.md for scope.

## Provenance

Upstream reference: https://github.com/epilliat/bandits, commit
`5496f85c0a02fc613a7648f40131dc020eb8a189`.
B3: https://arxiv.org/html/2602.18186v1, Algorithms 1-2.
BSH: https://proceedings.mlr.press/v202/zhao23g.html.
PROSE: https://arxiv.org/abs/2510.27319.

## Frozen experiments

Run from this directory with NumPy 2 or later. The screening runner verifies
source and configuration hashes before building. The lineage diagnostic
uses the same C++ policy implementation and a separate seed range.

~~~powershell
python locked.py
python lineage.py
~~~

For the full workloads run each command separately. The screening run
resumes completed shards. The lineage run starts from scratch.

~~~powershell
python locked.py --run
python lineage.py --full --workers 4
~~~

Outputs are in results/screening_full and results/lineage_full.
Use matplotlib for the optional plotting script.
