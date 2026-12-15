# Reproducing ALEX: An Updatable Adaptive Learned Index

[![CI](https://github.com/lldaryall/COP5725-project/actions/workflows/ci.yml/badge.svg)](https://github.com/lldaryall/COP5725-project/actions/workflows/ci.yml)

COP 5725 implementation-flavor project. Darya Pylypenko.

## Build and test

```
make            # or: cmake -B build && cmake --build build
make test
make check      # tests under AddressSanitizer + UndefinedBehaviorSanitizer
```

C++17, no dependencies beyond the vendored tlx headers. Use `make NATIVE=1` for
CPU-tuned runs, and `CXX=` / `CXXFLAGS=` to change the compiler or flags.

**Windows.** `cmake -S . -B build && cmake --build build --config Release` builds
the bench and the tests with MSVC, which is enough to develop on a Windows
machine. Not a measurement target: there are no perf counters there, and the
reference ALEX needs GCC intrinsics, so `make reference` and the validation
scripts are Linux/macOS only. **WSL2** (Ubuntu 24.04) runs everything Linux
does, including the reference ALEX and, on the AMD machine used here, the
hardware counters. The weeks 9–10 sweep in `results/windows/` is the one
MSVC-built result in this README; `results/linux/` reruns it with gcc.

**Linux via Docker.** `scripts/docker_run.sh` builds `docker/Dockerfile`
(Ubuntu 24.04) and runs the full check inside it: gcc and clang builds with the
tests, both sanitizer runs, the CMake build, a smoke run of every index and
pattern, and a perf-counter probe.

**CI.** Every push runs on GitHub Actions:
- Linux builds with gcc and clang (warnings as errors), the tests, and ASan + UBSan
- the CMake build and a macOS arm64 build
- validation against the authors' ALEX, built natively on x86: bulk-load
  structure exactly, and the write path for same-keys and no structural blow-up

## Running

```
./build/bench --index btree --dataset synthetic:lognormal --n 3000000 \
    --init 1000000 --ops 2000000 --mix writeheavy --csv results/runs.csv
./build/bench --help                         # all options

scripts/download_sosd.sh [books fb osm wiki] # real datasets (needs curl + zstd)
scripts/run_baselines.sh                     # index x dataset x mix grid
scripts/run_read_path.sh                     # midpoint read-only comparison
python3 scripts/analyze_read_path.py results/read_path.csv
scripts/run_drift.sh                         # extension sweep, throughput over time
python3 scripts/analyze_drift.py results/drift.csv results/drift_series.csv plots/
python3 scripts/summarize.py results/baselines.csv

scripts/fetch_alex_reference.sh              # the authors' ALEX, for validation
scripts/validate_alex.sh                     # bulk-load structure vs. the reference
scripts/validate_alex_inserts.sh             # write path vs. the reference
```

`INIT=50000000 OPS=50000000 scripts/run_baselines.sh` approaches the paper's
scale and needs a few GB of RAM per run. `--init all` bulk loads every unique key
of a dataset.

### Real datasets

`scripts/download_sosd.sh` fetches the four SOSD datasets (Marcus et al., VLDB
'20) from the SOSD Harvard Dataverse (doi:10.7910/DVN/JGVF9A). Each is a
200M-key uint64 file of 1.6 GB, checked against the Dataverse MD5 before it is
decompressed:

| Name | File | Contents |
|---|---|---|
| books | `books_200M_uint64` | Amazon book popularity |
| fb | `fb_200M_uint64` | Facebook user IDs |
| osm | `osm_cellids_200M_uint64` | OpenStreetMap cell IDs |
| wiki | `wiki_ts_200M_uint64` | Wikipedia edit timestamps; 90.4M after deduplication |

Every experiment script picks up whatever is in `data/`, or takes
`DATASETS="data/<file> ..."`.

### Full-scale runs on GitHub Actions

All four real datasets at full size, plus 200M-key synthetic ones, don't fit
this project's 8 GB development laptop. The **Benchmarks** workflow
(`.github/workflows/benchmarks.yml`) runs them on GitHub's x86 Linux runners
(4 vCPUs, 16 GB), one runner per dataset. Each job:

- downloads and caches the dataset
- enables perf counters
- runs the read-only comparison (ALEX, B+ tree, RMI sweep; 3 seeds)
- validates ALEX against the reference on that dataset

A final job merges the CSVs into one summary.

```
gh workflow run benchmarks.yml               # or the Actions tab -> Benchmarks -> Run
gh run download <run-id> -n results-merged   # read_path_full.csv, machine and validation logs
```

## Methodology

Follows the ALEX paper (Sec. 6.1):

- **Data.** The dataset is deduplicated and shuffled. The first `--init` keys are
  bulk loaded, and the remainder is the pool inserts are drawn from.
- **Mixes.** readonly (0% inserts), readheavy (5%), writeheavy (50%), writeonly (100%).
- **Lookups.** Lookups pick existing keys, Zipfian (θ = 0.99) by default, or
  uniform with `--lookup uniform`. Every lookup is checked for a hit.
- **Workload generation.** All operations are generated before timing starts.
- **Throughput.** Throughput is measured in `--windows` slices, so the series CSV
  shows throughput over the course of the run. That is how thrashing is told
  apart from steady degradation.
- **Latency.** Every 16th operation is timed individually to get p50, p99 and p99.9.
- **Memory.** `index_bytes` is the navigation structure, as the paper defines
  index size: B+ tree inner nodes, map node overhead, RMI models, and ALEX model
  nodes plus data-node metadata. `data_bytes` is key and payload storage: B+ tree
  leaves, the RMI's sorted array, and ALEX slots including gaps and bitmaps. The
  B+ tree and std::map are measured exactly with a counting allocator. RMI and
  ALEX sizes are computed from their allocations, as the reference's
  `model_size()` and `data_size()` do.
- **Hardware counters.** On Linux, cycles, instructions, LLC misses, branch
  misses and L1D misses per op come from `perf_event_open`, counted in user
  space over the same operations the throughput timer covers. Counting pauses
  around the per-window memory and structure walks, which for ALEX traverse
  the whole tree. If the kernel multiplexes the counter group, the values are
  scaled by enabled/running time and the bench prints a note. Lower
  `/proc/sys/kernel/perf_event_paranoid` to 2 or less if the columns come out empty.
- **Verification.** After each run, every bulk-loaded and inserted key is looked
  up and its payload checked. The process exits non-zero on any error.

### Distribution-shift patterns (extension)

Hot-range, drift and regime patterns are positioned in **quantile space** of the
bulk-loaded keys. That keeps a setting like "drift from q=0.1 at rate r"
comparable across datasets with very different raw key ranges. Quantiles above 1
or below 0 extrapolate past the largest or smallest key.

| Pattern | Controlled variables |
|---|---|
| `hotrange` | `--hot-center`, `--hot-width`; the hot share ramps `--hot-frac-start` → `--hot-frac-end` |
| `drift` | inserts ~ N(centre, `--drift-sigma`); centre = `--drift-from` + `--drift-rate` × (inserts since `--drift-start`) / 1M |
| `regime` | at `--regime-at`, switch to N(`--regime-center`, `--regime-sigma`), or to appends past the max with `--regime-append 1` |

If a target range has no unused integer keys left, the draw falls back to the
dataset pool. The fallback count is reported, so such runs are not mislabelled.

## ALEX implementation and validation

`include/alex.h` implements ALEX as described in the paper (Sec. 3–4) and the
authors' code. The read path and bulk loading:

- **Data nodes** are Gapped Arrays at 70% initial density. Keys are placed at their
  model-predicted slot, gaps hold the next key to their right, and lookups run an
  exponential search from the prediction.
- **Model nodes** route keys with a linear model over a power-of-two pointer array.
  A child can own 2^k aligned duplicate pointers.
- **The cost model** estimates exponential-search iterations and shifts per
  insert, using the reference's weights (20, 0.5, 20, 5e-7).
- **Bulk loading** picks each model node's fanout with the bottom-up fanout tree
  and merges cheap siblings.

**Validation against the authors' code.** `scripts/fetch_alex_reference.sh &&
scripts/validate_alex.sh` bulk loads both implementations with identical keys and
parameters. It then checks that the resulting trees have exactly the same number
of model nodes and data nodes and the same data bytes. That holds for all 24
combinations of 4 distributions × 3 sizes (100K–4M) × 2 max node sizes (16 MB,
64 KB), with 3 seeds each.

The reference uses x86 intrinsics, so on Apple Silicon `make reference` builds
for x86_64 and runs under Rosetta. Measured in the same process (to remove
allocation and translation noise), lookup throughput matches the reference within
a few percent on lognormal, normal and uniform keys. On sequential keys with deep
trees it's within about 10–20%. Two lessons from validating:

- **Model-size term.** It must charge the reference's data-node footprint
  (208 bytes, `Params::data_node_cost_bytes`), not our smaller struct (88 bytes).
  Otherwise the cost model builds about 5× more data nodes than ALEX does.
- **Float-to-int clamp.** It runs on every node visit, and clamping in `double`
  first cost 10–15% of throughput on easy datasets. `LinearModel::predict_clamped`
  uses the CPU's saturating conversion, which is well-defined for every input,
  unlike the reference's plain cast.

**Deliberate deviations from the reference** on the read path, all on edge cases:

- **Model fitting.** Models are fitted by least squares on keys offset by the
  first key, computed exactly in integers. The reference accumulates raw sums in
  `long double`, which is only a `double` on ARM.
- **Keys that collapse as doubles.** Models see keys as doubles, and near 2^63
  consecutive doubles are 2048 apart. Keys that round to the same double can't be
  routed apart, so such a node becomes one oversized data node. Splitting it would
  recurse forever, which our tests caught.
- **`UINT64_MAX` is reserved.** It's the gap sentinel, so lookups of it return
  "not found" instead of matching a gap.

### The write path (inserts, expansion, splits, adaptation)

The second half of `include/alex.h` implements the paper's insert algorithm
(Sec. 4.4–4.6, Algorithm 2) and the parts of the reference it needs:

- **Data node insert.** The model predicts a slot; an exponential search finds
  the correct insert position; if that slot is taken, the keys between it and
  the *closest* gap shift by one. Gaps keep holding the first real key to their
  right, which is what lets the exponential search work on gapped data.
- **Expansion.** A node that reaches 80% density (`kMaxDensity`) is rebuilt at
  60% (`kMinDensity`). The model is rescaled to the new capacity, or refitted if
  the node is small or the cost model asked for a retrain. A node whose inserts
  are ≥90% appends is rebuilt with its gaps at the end being appended to, so
  appends keep finding gaps instead of shifting.
- **Runtime cost tracking.** Each data node counts its lookups, inserts,
  exponential-search iterations and shifts, and compares the resulting cost
  against what the cost model predicted when it was built. A node is
  restructured on *significant deviation* (observed cost > 20 and > 1.5× the
  expectation) or *catastrophic cost* (> 100 shifts per insert).
- **Splits.** The cost model chooses between expanding the node in place and
  splitting it in two. A split goes **sideways** into the parent's duplicate
  pointer slots, doubling the parent's pointer array first if the node owns only
  one slot, or **downwards** into a new model node when the parent cannot grow
  (or when the node is the root).
- **Out-of-domain inserts.** Keys past the indexed key domain pile into the
  outermost data node. Once enough have (the reference's thresholds: 5 keys and
  2× more than randomness would explain, or 1000 outright), the root's domain is
  grown by a power of two: its pointer array expands if the result still fits the
  fanout limit, otherwise a new root is created above it. The keys that now route
  into the new slots are moved out of the outermost node. `--regime-append 1` is
  the workload that stresses this.

**The adaptation ablation.** `--alex-adapt 0` turns off the cost-model-driven
part only: nodes still expand, and still split when they hit the node size
limit, but a node whose observed cost has drifted from its expectation is left
alone. That separates ALEX's adaptivity from the Gapped Array's own tolerance
for inserts, which is what Wk 9–10 measures. `scripts/run_drift.sh` runs every
ALEX configuration both ways and labels the second `...|noadapt`.

The structure counters (`expansions`, `expand_and_retrains`, `downward_splits`,
`sideways_splits`, `model_node_expansions`, `root_expansions`) are written to the
`counters` column of both the summary and the per-window series CSV, so
restructuring events can be lined up against the throughput windows.

**Validation.** `tests/test_main.cpp` inserts against a `std::map` oracle while
re-checking ALEX's structural invariants as the tree expands, splits and grows
its domain — including the invariant inserts can break, that every key a data
node holds must route back to that node. It covers the four distributions,
appends in both directions, hot ranges, descending inserts, duplicates, an
extreme key range, keys that collapse to one double, and the three drift
patterns through the real workload generator, at both 16 MB and small node
sizes, with adaptation on and off.

`scripts/validate_alex_inserts.sh` runs the same write-heavy workloads through
this implementation and the authors' and compares them. Unlike bulk loading,
inserts are **not** expected to match exactly: both implementations pick split
boundaries from floating-point values, and this reimplementation deliberately
differs in three places. So it checks that ours indexes every key with zero
errors, that data and model node counts stay within 3× of the reference's, and
that ours is not more than 3× larger in index size or split count. It prints
the per-run numbers to be read rather than just to go green. One counter is not
comparable at all: the reference only folds a node's automatic expansions into
`num_expand_and_scales` when that node *later* gets restructured, so its figure
undercounts real expansions, while ours counts every one.

**Result** (`results/linux/validate_inserts.txt`; 4 distributions × 200K and 2M
keys × 16 MB and 64 KB nodes × 5 patterns = 80 configurations): ours had 0
errors everywhere, and its structure stayed within tolerance of the reference's
in all 80. Data node counts agree within a few percent almost everywhere.
Running it also turned up two problems **in the reference**, both on the
`append` pattern:

- **A lookup routing bug.** On sequential keys with 64 KB nodes, the reference
  loses keys: at 200K keys, bulk-loaded key 200000 sits in the leaf that starts
  at 200000, but the parent routes lookups for it to the previous leaf
  (199976–199998), so `get_payload` misses it for the rest of the run (1–2
  verify errors at 200K and 2M keys). This is the boundary off-by-one that the
  reference's split code repairs by walking forward; its lookup has a fallback
  for near-integer predictions, but this key falls outside its 10·ε window.
  Ours partitions by the routing function itself, so it cannot happen here.
- **Lopsided-split growth.** On normal keys at 2M keys with 16 MB nodes, the
  reference's index reaches 33.7 MB against ours' 0.15 MB, with the same data
  bytes. Tracing it: the appended keys sit in a sliver of one leaf, so each
  sideways split halves the slot range but leaves all 19,484 keys on one side.
  The reference splits that same leaf about 20 times in a row, doubling the
  parent's pointer array each time to the 2^21-pointer fanout limit, then
  splits downward and repeats in the new model node. This is exactly what the
  "lopsided splits" deviation below was written to avoid, and confirms it.

The script reports both as reference defects instead of failing on them. Any
other reference failure (an exception or crash) still aborts it.

**Further deliberate deviations, on the write path:**

- **Split partitioning.** A splitting node's keys are partitioned by the
  parent's own routing function (`predict_clamped`), using a binary search over
  the sorted keys. The reference computes a boundary *value*, takes its lower
  bound, then walks forward to repair off-by-one errors. Partitioning by the
  routing function itself makes "every key routes to the node that holds it"
  true by construction rather than by correction.
- **Root expansion.** The outermost data node is rebuilt from the keys it keeps;
  the reference keeps the node and erases the moved range in place. Rebuilding
  also refits its model to what it still holds.
- **Child models on split.** Each new child's model is refitted on the keys it
  actually receives. The reference reuses the parent's model, shifted and
  scaled, when it is splitting a node that hit the size limit.
- **Unsplittable nodes.** A node whose keys all collapse to the same double
  cannot be routed apart by any model, so it is allowed to grow past the node
  size limit instead of splitting forever — the same concession bulk loading
  already makes. If restructuring fails to make progress ten times in a row, the
  node is marked unsplittable and from then on only expands.
- **Lopsided splits.** A split halves the node's *slot range*. After a root
  expansion doubles the key domain, appends sit in a sliver at the start of the
  new range, so halving it leaves (nearly) every key on one side. Splitting once,
  as the reference's split code does, keeps that still-oversized half until its
  next threshold, when the same thing happens again; here the node grew about 1.8× per round, to 170× the size
  limit in a unit test. So after a split, while the fuller half is still over
  the size limit, it is split again straight away. Each halving narrows the
  slot range, so the keys separate after about log2(range / sliver) rounds,
  and those rounds are mostly sideways (a parent's pointer array can double up
  to the fanout limit first), so the tree does not get deeper per round. An
  earlier attempt that split such nodes downwards by the keys' median instead
  built a chain of 195 model nodes under appends. A node under the size limit
  still gets exactly one split, so cost-driven splits are unchanged.
- **The size limit also binds "expand and retrain".** When a node at its
  expansion threshold trips the cost-deviation check, the cost model chooses
  between expanding in place and splitting. Here, expanding in place is only
  an option if the expanded node still fits the size limit.



## Full-scale results (real datasets, 200M keys)

These are the paper-scale runs from the **Benchmarks** workflow on GitHub's x86
Linux runners: all four SOSD datasets with every unique key bulk loaded, plus
200M-key synthetic sets. Each index serves 10M Zipfian lookups, and throughput
is the median of 3 seeds. All 126 runs verified every key with 0 errors, and
peak memory was 7.8 GB per process. Raw data is in `results/full_scale/`, as
`read_path.csv` plus per-job `machine-*.txt` and `validate-*.txt` files.

```
dataset                     keys     ALEX  B+tree   RMI*    map   ALEX/B+ ALEX/RMI   B+ idx/ALEX idx RMI idx/ALEX idx  RMI* models
----------------------------------------------------------------------------------------------------------------------------------
books_200M_uint64      200000000     7.45    1.72   5.99      -     4.34x    1.24x           1441.5x          2731.4x  16777216
fb_200M_uint64         199999999     2.41    1.96   1.76      -     1.23x    1.37x              7.2x             0.2x  262144
osm_cellids_200M_uint64 200000000     2.47    1.63   4.38      -     1.52x    0.56x              4.9x             9.3x  16777216
synthetic:lognormal    200000000     9.27    1.82   7.47      -     5.09x    1.24x             12.6x            23.8x  16777216
synthetic:normal       200000000    10.02    1.76   6.93      -     5.70x    1.45x           1850.8x          3506.9x  16777216
synthetic:uniform      200000000    12.46    2.07   9.81      -     6.01x    1.27x           2523.0x          4780.7x  16777216
wiki_ts_200M_uint64     90437011    11.02    1.77   7.85      -     6.24x    1.40x             51.5x           215.7x  16777216
```

Each dataset ran on one runner, so its indexes are compared on the same CPU.
GitHub assigned different AMD EPYC models across jobs, so absolute Mops/s are
not comparable *between* datasets:

| CPU | Datasets |
|---|---|
| AMD EPYC 7763 | lognormal, normal, osm |
| AMD EPYC 9V45 | fb, uniform |
| AMD EPYC 9V74 | books, wiki |

**Against the paper's claims:**

| Paper claim | Full scale |
|---|---|
| ALEX beats the B+ tree (up to 4.1×) and never loses | Reproduced, all 7 datasets: 1.23× (fb) to 6.24× (wiki). Above 4× on books, wiki and every synthetic set. |
| Index up to ~2000× smaller than a B+ tree's | Reproduced: 1,441× (books), 1,851× (normal), 2,523× (uniform). Only 4.9–51× on the hard real datasets (osm, fb, wiki). |
| Up to 2.2× faster than the Learned Index (RMI), with a smaller index | Mostly reproduced: ALEX is faster on 6 of 7 datasets (1.24–1.45×), and on 5 of those its index is 24–4,800× smaller. **Not on osm**: the tuned RMI is 1.8× faster there, though ALEX's index is still 9× smaller. On fb, ALEX is faster but its index is 5× larger. |

**What the hard datasets show.** osm and fb are the datasets SOSD and the
updatable-index studies flag as hard to learn. On osm, cell IDs have no smooth
local structure. On fb, a few huge outlier IDs make linear models fit the bulk
of the keys badly.

On both, ALEX's margin over the B+ tree shrinks to 1.2–1.5×. It needs thousands
of model nodes (osm: about 6,900 at 10M keys, against 1–31 on books and wiki)
and loses its index-size advantage. That matches Wongkham et al.'s finding,
summarized in the literature survey, that ALEX's throughput drops sharply from
easy to hard data. It also motivates the drift extension: hard regions of the
key space are where adaptation has to work.

**Validation on real data.** In reference-exact mode, ALEX's structure matches
the authors' implementation exactly on all four real datasets (1M and 10M keys,
3 seeds), and lookup throughput is within about 5% of theirs. With our default,
more precise model fit, structure is identical on books and fb. On wiki and osm
it differs by up to 0.1% of nodes: tiny floating-point differences flip
near-ties in the cost model on hard data.

### Linux run (gcc, with hardware counters) — the results of record

Everything is in `results/linux/`: the CSVs, the bench logs,
`analysis_*.txt` (four tables each, including the counters) and `plots_*/`.

**Where.** WSL2 Ubuntu 24.04 on the same AMD Ryzen 5 5600X as the Windows run
below, gcc 13.3 `-O3 -march=native`. Throughput is the median of 3 seeds
(42, 43, 44) everywhere. Every run except ALEX with adaptation off at 10M / 16
MB ran alone; those 30 ran three at a time, one job per seed (their 10–300×
slowdowns dwarf the interference). Every run verified every key: **0 errors in
330 runs**. Perf counters were recorded on every run and never multiplexed;
cycles per op × throughput gives 4.4–4.65 GHz throughout, the CPU's boost
clock.

**10M bulk-loaded keys, 20M operations, 16 MB max node size (ALEX's default):**

```
config          B+tree    ALEX  no-adapt  adapt/no-adapt  ALEX/B+  ALEX p99 on/off (ns)
hot_w0.1          2.26    5.15      3.56          1.45x    2.27x      581 / 794
hot_w0.01         2.24    4.68      0.55          8.56x    2.09x      679 / 49806
hot_w0.001        2.30    5.00      0.51          9.74x    2.17x      620 / 56164
drift_r0          2.38    4.71      1.21          3.91x    1.98x      649 / 16018
drift_r0.01       2.88    5.08      0.53          9.54x    1.76x      578 / 47847
drift_r0.1        3.32    6.70      0.29           23x     2.02x      481 / 114467
drift_r0.5        3.95    7.10      0.03          243x     1.79x      454 / 282693
drift_r2          4.28    6.85      0.02          307x     1.60x      489 / 358332
regime_append     3.13    6.35      0.70          9.13x    2.03x      550 / 35561
regime_band       2.41    5.23      2.53          2.06x    2.17x      588 / 1628
```

**10M keys, 64 KB max node size:** adaptation on/off is 0.97–1.02× in every
configuration (ALEX 3.8–6.4 Mops/s either way). **1M keys:** with 16 MB nodes
adaptation is worth up to 101× (`drift_r2`) and ALEX beats the B+ tree in all
10 configurations (1.14–1.67×); with 64 KB nodes adaptation is 0.90–1.02×.

**Hardware counters per op, 10M / 16 MB** (median of 3 seeds; full table in
`analysis_10M.txt`):

```
config          series        cycles     instr  LLC miss  L1D miss   br miss
hot_w0.01       btree           2011       670     26.31     28.83     13.62
hot_w0.01       alex             961       554     16.31     19.52      6.68
hot_w0.01       alex-noadapt    8132      9834    129.21   1327.14      7.28
drift_r2        btree           1032       675     12.69     20.50      9.85
drift_r2        alex             644       619      5.53     11.64      6.97
drift_r2        alex-noadapt  195120    221414   2639.81  35493.60     10.78
```

**What this run shows**, beyond confirming the Windows findings below:

- **The collapse without adaptation is shifting work.** At `drift_r2`,
  ALEX without adaptation executes 221,414 instructions and takes 35,494 L1D
  misses per operation, against 619 and 12 with adaptation: inserts into a
  node that has grown huge and whose model has gone stale shift long runs of
  keys. Branch misses barely move (7 → 11), so the slow path is not a search
  going wrong, it is memory traffic.
- **Adaptive ALEX's advantage over the B+ tree is memory and branches, not
  instructions.** In every configuration it takes 44–62% of the B+ tree's
  cycles, 36–61% fewer last-level-cache misses and 29–54% fewer branch
  misses per operation, while its instruction count is similar (518–846
  against 656–677; higher on `drift_r0.01` and `regime_append`).
- **The cliff is reproducible.** In `drift_r0.5`, ALEX without adaptation
  holds ~5.5 Mops/s for about 3.6M operations, then drops to ~0.03 within one
  window, at the same point as on Windows.
- **Small nodes make adaptation irrelevant.** At 64 KB nodes it is within ±3%
  at 10M keys, so the 64 KB size limit alone does all the needed splitting.
- **At 16 MB nodes the index tends to jump to ~17 MB.** Sideways splits
  double a model node's pointer array, and at 16 MB nodes one array can grow
  to the 2^21-pointer fanout limit (16.8 MB). At 10M keys ALEX's index ends at
  17–19 MB in 9 of 10 configurations with adaptation and 5 of 10 without; at
  1M keys, 5 of 10 with adaptation and none without (3–9 MB). It is a memory
  cost of splitting, not of lookups, and data bytes are unaffected.

**gcc vs. MSVC.** ALEX's own throughput is close on both (e.g. 5.15 vs 4.96
Mops/s on `hot_w0.1`), but the B+ tree is about 20% slower under gcc, so
ALEX's lead at 10M keys is 1.60–2.27× here against 1.45–1.82× under MSVC. The
adaptation-off collapse is 2–4× milder under gcc at the extremes (243–307×
against 879–912× on the drift rates 0.5 and 2), consistent with faster key
shifting; its direction, its onset and every qualitative conclusion are the
same. At 1M keys ALEX now wins all 10 configurations against the B+ tree,
where under MSVC it lost narrowly on two.

### Earlier run: Windows / MSVC

**Where these were measured.** Windows 11 on an AMD Ryzen 5 5600X (6 cores, 32
GB), MSVC 19.50 `/O2`, which this project otherwise treats as a development
loop, not a measurement target: there are no perf counters and the reference
ALEX does not build. Within each table every index ran on the same machine
and build, so the *ratios* are meaningful; the absolute Mops/s are not
comparable with the Linux results above. Throughput is the median of 3 seeds,
except ALEX with adaptation off at 10M keys, which is one seed (those runs take
up to 30 minutes each, so they ran three at a time; their 8–900× slowdowns
dwarf the interference). Every run verified every key: 0 errors in 250 runs.

**10M bulk-loaded keys, 20M operations, 16 MB max node size (ALEX's default):**

```
config          B+tree    ALEX  ALEX no-adapt  adapt/no-adapt  ALEX/B+   ALEX p99 on/off (ns)
hot_w0.1          2.75    4.96       1.54           3.2x        1.80x      600 / 1000
hot_w0.01         2.79    4.57       0.14            33x        1.64x      800 / 228000
hot_w0.001        2.81    5.09       0.11            47x        1.82x      700 / 250700
drift_r0          3.15    4.61       0.32            14x        1.46x      700 / 83200
drift_r0.01       3.72    5.52       0.61             9x        1.48x      600 / 44100
drift_r0.1        4.25    7.26       0.11            68x        1.71x      500 / 374400
drift_r0.5        4.53    7.62       0.01           879x        1.68x      400 / 750300
drift_r2          4.86    7.04       0.01           912x        1.45x      500 / 773800
regime_append     3.60    6.12       0.15            41x        1.70x      600 / 165500
regime_band       2.87    5.21       0.65             8x        1.82x      600 / 27400
```

`hot_wW` sends a share of inserts that ramps from 0 to 100% to a slice of
quantile width W; `drift_rR` moves a narrow insert distribution at R quantile
units per million inserts; `regime_*` switches halfway, to a narrow band or to
appends past the maximum key.


**1M keys, 2M operations** (3 seeds throughout; `analysis_1M*.txt`):

```
                    ---------- 16 MB nodes ----------          -- 64 KB nodes --
config         map  B+tree   ALEX  no-adapt  adapt/off  ALEX/B+    ALEX  no-adapt  adapt/off
hot_w0.1      2.08   4.55    6.27    3.54      1.77x     1.38x     6.75    7.33     0.92x
hot_w0.01     2.02   4.60    5.77    0.07        77x     1.25x     6.49    6.87     0.94x
hot_w0.001    2.01   4.73    5.89    0.04       131x     1.25x     6.25    6.08     1.03x
drift_r0      2.14   6.35    6.04    0.94       6.4x     0.95x     6.31    6.56     0.96x
drift_r0.01   1.87   6.43    6.51    0.23        28x     1.01x     6.33    6.45     0.98x
drift_r0.1    2.43   7.00    7.50    3.59       2.1x     1.07x     7.74    8.61     0.90x
drift_r0.5    2.96   7.05    6.39    1.43       4.5x     0.91x     8.17    9.07     0.90x
drift_r2      3.09   6.80    7.81    0.02       327x     1.15x     7.93    6.74     1.18x
regime_append 2.41   5.82    8.29    8.68      0.95x     1.42x     7.83    7.49     1.04x
regime_band   1.89   5.38    6.99    3.09       2.3x     1.30x     6.84    7.08     0.97x
```

At 1M keys ALEX's margin over the B+ tree is thin (0.91–1.42×) and it loses
narrowly on `drift_r0` and `drift_r0.5`; at 10M it wins everywhere. As in the
read-only results, ALEX's advantage grows with the number of keys.

