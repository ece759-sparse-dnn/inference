# inference

Serial, OpenMP, and CUDA implementations of the
[Sparse Deep Neural Network Graph Challenge](https://graphchallenge.mit.edu/challenges/)
inference, with benchmarks.

## Status

| Component | State |
| --------- | ----- |
| Dataset download / conversion (`sdnn-tools`) | working |
| Python reference inference (`sdnn-tools verify`) | working |
| C++ dataset loader (`sdnn::load_dataset`) | working |
| Benchmark driver (`sdnn_run`) | working |
| Serial backend | working |
| OpenMP backend | working |
| CUDA backend | working |

## Dependencies

- GCC (15.2)
- CMake (Minimum 3.25)
- Ninja (1.13)
- CUDA (13.0.0; the CHTC image uses 12.8.1 + GCC 14 to match CHTC's drivers,
  see `scripts/chtc/sdnn.def`)
- Python (3.12)
- UV (0.13)

## Quickstart + Usage

For help / info,
```bash
uv run --project python sdnn-tools -h
```
To download and serialize datasets in one streamed pass (no raw TSVs on disk),
```bash
uv run --project python sdnn-tools fetch -h
uv run --project python sdnn-tools fetch -s 1024
```
Or, to keep the raw TSVs, download and then serialize them separately,
```bash
uv run --project python sdnn-tools download -s 1024
uv run --project python sdnn-tools convert -h
uv run --project python sdnn-tools convert -s 1024
```
To verify that inference on datasets gives correct results,
```bash
uv run --project python sdnn-tools verify -h
uv run --project python sdnn-tools verify -s 1024 --layers 120
```

For building the C++ applications,
```bash
cmake --preset debug
cmake --build --preset debug
```

To run the serial inference backend,
```bash
./build/debug/apps/sdnn_run --backend serial --size 1024 --layers 120
```

To run the OpenMP inference backend,
```bash
./build/debug/apps/sdnn_run --backend openmp --size 1024 --layers 120
```

To run C++ testing,
```bash
ctest --preset debug
```

## Datasets

> [!WARNING]
> The data sets for 4096 Neurons onwards are quite large.

Datasets are downloaded and serialized by the `sdnn-tools` Python package.
See [`python/README.md`](python/README.md) for info about subcommands, the data root and
 directory layout, and
[`python/src/sdnn_tools/README.md`](python/src/sdnn_tools/README.md) for the
current serialized format.

## Building w/ CMake

| Preset | Description |
| ------ | ----------- |
| `debug` | Debug, CPU only |
| `asan` | Debug + ASan/UBSan (Linux) |
| `release` | Release, CPU only, `-march=native` |
| `cuda-euler` | Release + CUDA, sm_89 |
| `cuda-chtc` | Release + CUDA, sm_80/89/90/120 |

```bash
cmake --preset <preset>
cmake --build --preset <preset>
ctest --preset <preset>    # debug, asan, release only
```

> [!WARNING]
> `-march=native` targets the CPU the build itself runs on.

## CUDA active row compaction

Setting `cuda.compact_after=K` packs the active images after layer K (1 ≤ K < L);
the `cuda_compact8` preset uses K = 8.
Subsequent layers run on the packed rows, and the backend returns the original
image IDs. Timing includes detection, packing and ID recovery. Both activation
buffers still have their original capacity.

```bash
./build/cuda-euler/apps/sdnn_run --backend cuda --size 1024 --layers 120
./build/cuda-euler/apps/sdnn_run --backend cuda_compact8 --size 1024 --layers 120
./build/cuda-euler/apps/sdnn_run --backend cuda --set cuda.compact_after=7
```

To repeat the layer sweep, run the following inside a single GPU allocation
with `SDNN_DATA_DIR` pointing to the converted official data.

```bash
python3 scripts/sweep_compaction.py ./build/cuda-euler/apps/sdnn_run timings.csv
```

The sweep measures every candidate in three shuffled rounds. It retests the
fastest five alongside layers 8 and 10 and the uncompressed baseline in balanced
order. In Euler job 128922 on one RTX 4000 SFF Ada, confirmation medians were
324.0 ms at layer 7, 324.4 ms at layer 8 and 1,440.9 ms without compaction.

`cuda.compact_every=N` compacts again every N layers after the first
compaction. `cuda.compact_on=gpu` builds the row list on the GPU with CUB, so
each step only copies back the new row count.

Compaction and dedup don't move rows themselves: the layer before records
which rows are nonzero (and, for dedup, their hashes), and the layer after
reads the kept rows in place and writes them packed.

## CUDA row deduplication

`cuda.dedup_every=K` deduplicates rows every K layers: all-zero rows are
dropped and bitwise-identical rows are merged, so later layers compute each
distinct row once. Rows are grouped by hash and compared bit for bit, so the
result is exact. With `cuda.dedup_backoff=1` the interval doubles while
nothing is merged and dedup stops at one row; `cuda_dedup_auto` uses K = 1
with backoff.

On the official 1024 and 4096 networks the surviving images become identical
by about layer 30, so later layers compute a single row.

```bash
./build/cuda-euler/apps/sdnn_run --backend cuda_dedup_auto --size 1024 --layers 120
```

## CUDA thread coarsening

`cuda.images_per_thread=K` (1, 2, 4 or 8) makes each thread compute one
neuron for K images, reusing each loaded weight K times. Results are bitwise
identical for every K. Presets: `cuda_coarse` (K = 4) and `cuda_coarse_dedup`
(K = 8 with `cuda_dedup_auto`, `compact_on=gpu` and `warp_rows=8`).

```bash
./build/cuda-euler/apps/sdnn_run --backend cuda --set cuda.images_per_thread=8
```

## CUDA few-row kernel

`cuda.warp_rows=R` computes layers with at most R rows with one warp per
neuron instead of one thread, so a neuron's entries load in parallel. Once
dedup leaves a few rows, the thread kernel runs only `neurons / 256` blocks
and is latency bound. The warp kernel sums in a different order; all rows of
a layer use the same kernel, so dedup is unaffected.

```bash
./build/cuda-euler/apps/sdnn_run --backend cuda_dedup_auto --set cuda.warp_rows=8 --size 1024 --layers 1920
```

## CUDA tiled kernel

`cuda.kernel=tiled` gives each block of 512 threads K images
(`cuda.images_per_thread`). The block copies the K input rows into shared
memory once, then its threads loop over all neurons, so each layer's random
activation gathers (`width` per neuron and image) read shared memory instead
of L2/DRAM. Entries are summed in the same order as the `ell` kernel, so
results are bitwise identical. Layers with at most `cuda.warp_rows` rows still
use the few-row kernel, and layers with fewer than `cuda.tiled_min_blocks`
groups of K rows (default: one per SM) use the `ell` kernel, since a few
tiled blocks would leave most SMs idle once compaction or dedup shrinks the
rows. Presets: `cuda_tiled` (K = 1) and `cuda_tiled_dedup`
(`cuda_coarse_dedup` with the tiled kernel and K = 2).

A block needs K × neurons × 4 B of shared memory. A run whose tile doesn't fit
fails at the start with an error naming both sizes:

| neurons | per image | RTX 4000 Ada (99 KB) | A100 (163 KB) | H100 (227 KB) |
|---:|---:|---|---|---|
| 1024 | 4 KB | K ≤ 8 | K ≤ 8 | K ≤ 8 |
| 4096 | 16 KB | K ≤ 4 | K ≤ 8 | K ≤ 8 |
| 16384 | 64 KB | K = 1 | K ≤ 2 | K ≤ 2 |
| 65536 | 256 KB | — | — | — |

```bash
./build/cuda-euler/apps/sdnn_run --backend cuda_tiled --set cuda.images_per_thread=4 --size 4096 --layers 120
```

## CUDA GPU-side setup

`cuda.setup=gpu` uploads the weights and images as CSR and converts them on
the device: images are scattered into the zeroed dense activations, and each
layer's transposed ELL is built by a stable radix sort of its nonzeros by
column (CUB), which keeps the same order as the host's `ell::from_transpose`.
The host does no conversion, and the image upload is CSR instead of dense
(3 GB instead of 15.7 GB at 65536 neurons). Preset: `cuda_gpu_setup`.

```bash
./build/cuda-euler/apps/sdnn_run --backend cuda_gpu_setup --size 1024 --layers 120
```

## CUDA image batching

`cuda.batch=N` runs N images at a time through all layers (with their own
compaction and dedup) and merges the results. The weights are set up once;
only one batch's activations are on the device. The default, 0, picks the most
images that fit in free GPU memory once the weights are resident, which is
every image unless the network is large (65536 neurons needs about 31.5 GB for
all 60000 images). With `cuda.setup=host` only one batch is densified on the
host too.

```bash
./build/cuda-chtc/apps/sdnn_run --backend cuda_gpu_setup --size 65536 --layers 120
./build/cuda-euler/apps/sdnn_run --backend cuda --set cuda.batch=10000
```

## CUDA best configuration

`cuda_best` turns on every optimization that helps: GPU setup, K = 8,
dedup every layer with backoff and the row list built on the GPU, and the
few-row kernel for layers with at most 8 rows. `results/final/` has it and
each ablation configuration at 1024 and 4096 neurons and every depth.

```bash
./build/cuda-euler/apps/sdnn_run --backend cuda_best --size 1024 --layers 1920
```

## Running

```bash
./build/<preset>/apps/sdnn_run \
  [--backend NAME] [--size N] [--layers L] [--data-dir DIR] [--csv FILE] \
  [--set KEY=VALUE]... [--warmup N] [--repeat N] [--phases FILE]
```

| Option | Default |
| ------ | ------- |
| `--backend` | `serial` |
| `--size` | `1024` |
| `--layers` | `120` |
| `--data-dir` | `$SDNN_DATA_DIR`, else `inference/data` |
| `--csv` | none |
| `--set` | the backend preset's options |
| `--warmup` | `0` |
| `--repeat` | `1` |
| `--phases` | none |

`--backend` takes a backend or one of its presets (`sdnn_run` with no
arguments lists them). `--set` overrides one option of that preset and may be
repeated; the CSV `backend` column then reads e.g. `cuda+cuda.compact_after=7`.
Keys are prefixed by the backend they belong to, and a key for another backend
is an error (e.g. `cuda.*` with the default `serial` backend), so the CSV never
labels a run with an option it ignored.

| Key | Backends | Meaning |
| --- | -------- | ------- |
| `cuda.setup` | `cuda*` | `host` or `gpu`: where CSR is converted to dense images and ELL weights |
| `cuda.batch` | `cuda*` | images per pass through all layers; 0 for the most that fit in free GPU memory (all images if they fit) |
| `cuda.stream_weights` | `cuda*` | `0` or `1`: copy layer weights while earlier layers run |
| `cuda.kernel` | `cuda*` | `ell` or `tiled` (K images per block staged in shared memory; must fit, see above) |
| `cuda.tiled_min_blocks` | `cuda*` | with `tiled`, layers with fewer tiled blocks than this use `ell`; 0 = one per SM, 1 = always tiled |
| `cuda.images_per_thread` | `cuda*` | images each thread computes (thread coarsening): 1, 2, 4 or 8 |
| `cuda.compact_after` | `cuda*` | compact active rows after layer K; 0 disables |
| `cuda.compact_every` | `cuda*` | layers between later compactions; 0 compacts once |
| `cuda.compact_on` | `cuda*` | `host` or `gpu`: where the compacted row list is built |
| `cuda.dedup_every` | `cuda*` | merge identical rows every K layers; 0 disables |
| `cuda.dedup_backoff` | `cuda*` | `0` or `1`: adapt the dedup interval |
| `cuda.warp_rows` | `cuda*` | layers with at most this many rows use one warp per neuron; 0 disables |

Every key accepts its default (`host`, `0`, `ell`, `1`, ...). Values for
optimizations that haven't landed yet parse but are rejected as not
implemented (`require_implemented` in `src/config.cpp`), so no run is labeled
with an option the backend ignored.

The program loads `<data>/bin/neuron<size>`, benchmarks the backend's
inference, and checks the active rows against the truth categories. One CSV
row is always printed to stdout with the format

```text
backend,neurons,layers,images,threads,seconds,edges_per_second,pass
```

`--warmup N` runs inference N times untimed first, so one-time costs (CUDA
context creation, OpenMP thread startup) stay out of the measurement.
`--repeat N` times N runs; `seconds` is their median and `pass` requires every
run to match. The defaults time a single cold run, as before.

`--phases FILE` appends a per-phase breakdown of every timed run to FILE, one
row per phase:

```text
backend,neurons,layers,images,threads,rep,phase,ms
```

Backends name their own phases (e.g. `convert`, `upload`, `layers`) and record
them with `sdnn::record_phase` (`sdnn/phases.hpp`), which does nothing unless
`--phases` was given. `sdnn_run` adds a `total` row per run, the same
measurement as `seconds`, so missing time shows up as a gap. A backend that
records nothing still gets its `total` rows.

The CUDA backends record `init` (CUDA context creation), `convert` (CSR to
ELL and dense on the CPU), `upload` (`cudaMalloc` and host-to-device copies),
`layers` (the layer kernels), `compact` (only with `cuda.compact_after`),
`dedup` (only with `cuda.dedup_every`) and
`result` (finding the active rows and copying them back). Everything after
`init` is timed with CUDA events (`src/cuda/phase_timeline.cuh`), since kernel
launches return before the kernels run. Use `--warmup 1` for steady-state
numbers: a cold run's `init` is context creation, and its first kernel launch
also loads the kernels, which lands in `layers`.

```bash
./build/cuda-euler/apps/sdnn_run --backend cuda_compact8 --warmup 1 --repeat 5 \
  --phases phases.csv
```

`OMP_NUM_THREADS` should be set for OpenMP runs.

## Benchmark matrix

`scripts/bench_matrix.py` runs every configuration in one or more matrix
files and collects `sdnn_run`'s CSVs in one directory;
`scripts/summarize_matrix.py` turns that into tables. Both use only the
Python standard library.

A matrix file lists sizes, depths and configurations (a backend or preset,
plus optional `--set` flags), one per line:

```text
sizes 1024 4096
layers 120 480
cuda
cuda_compact8
cuda --set cuda.compact_after=7
```

```bash
python3 scripts/bench_matrix.py ./build/cuda-euler/apps/sdnn_run results/run1 \
  scripts/matrix/smoke.txt [--warmup 1] [--repeat 5] [--rounds 1] [--sizes 1024]
python3 scripts/summarize_matrix.py results/run1 [--baseline cuda]
```

| Matrix | Purpose |
| ------ | ------- |
| `scripts/matrix/smoke.txt` | seconds-long check that build, data and scripts work |
| `scripts/matrix/baseline.txt` | `cuda` and `cuda_compact8` at every size × depth |
| `scripts/matrix/ablation.txt` | baseline + X and best − X per optimization |

`scripts/ablation_table.py RESULTS_DIR...` turns an ablation run into
speedup tables (kernel and end-to-end time) for each optimization, pairing
configurations by the `# name` after each line of `ablation.txt`.

Each configuration runs `--rounds` times in a shuffled order per round.
Sizes without converted data are skipped. Failed runs (non-zero exit: wrong
result, out of memory, rejected option) go to `failures.csv` and make the
script exit 1. The summary prints, per dataset, median ms, edges/s, speedup
over `--baseline`, speedup over the run's own preset (`cuda+cuda.X=Y` vs
`cuda`), and median ms per phase. It also writes `summary.csv` and
`phases_summary.csv`, and leaves out any configuration with a failing run.

On Euler, `sbatch scripts/slurm/matrix.sbatch MATRIX...` runs a matrix and
the summary on a GPU node (results in `results/<jobid>/`). On CHTC,
`MATRIX="scripts/matrix/baseline.txt" scripts/chtc/submit.sh bench SIZE...`
runs it at each size (results in `results/matrix/` in the job's tarball).

### Comparing two commits

To check that a change didn't slow anything down (or to measure what it
sped up), run the same matrix with the old and the new build in one job:
both share the GPU and any drift, so the difference is the code.

```bash
COMPARE=origin/main MATRIX=scripts/matrix/smoke.txt scripts/chtc/submit.sh bench 1024
```

The job builds the committed `HEAD` and `COMPARE` (any git revision),
interleaves their runs, and ends `results/matrix/summary.txt` with a table of
each configuration's median total and phases, then vs now, plus
`compare.csv`. Old builds that reject a newer option are listed as not
compared, without failing the job. Locally or on Euler, the same thing is
`bench_matrix.py NEW_SDNN_RUN OUT MATRIX... --compare-to OLD_SDNN_RUN`
followed by `summarize_matrix.py OUT --compare OUT/compare`.

### Profiling

```bash
sbatch scripts/slurm/profile.sbatch BACKEND SIZE LAYERS [--set KEY=VALUE]...
```

Runs Nsight Compute on one layer kernel (throughput, memory traffic, L2 hit
rate, occupancy) and Nsight Systems on the whole run (timeline, kernel and
copy summary), writing reports to `results/profile-<jobid>/`. `SKIP=N`
chooses the layer `ncu` profiles (launch N+1, e.g. one after compaction);
`TOOLS=ncu` or `TOOLS=nsys` runs only one profiler. Open the `.ncu-rep` and
`.nsys-rep` files in the Nsight GUIs.

## Running on Euler (Slurm)

Euler is for building and testing on small datasets (1024 neurons). 
Larger runs should use CHTC (files are too big for euler); see
[`scripts/chtc/README.md`](scripts/chtc/README.md). 
Practically speaking, shared dataset directories aren't an option (max size 1000MB)

Use Slurm. All scripts live in `scripts/slurm/` and are run from the repo root.

### Datasets

From the login node, run
```bash
scripts/slurm/data.sh
```

This installs uv into `~/.local/bin` if it isn't on your `PATH`, then
runs `sdnn-tools fetch` into `data/` in the repo, where `sdnn_run` and the
Slurm scripts look by default. Sizes that are already converted are skipped.
No raw TSVs are written, so disk use is just the converted size.

To keep the data elsewhere, export `SDNN_DATA_DIR` (in `~/.zshrc`, or
`~/.bashrc` for bash).

> [!WARNING]
> Data counts against your home quota. Converted sizes are roughly 0.5 GB
> (1024), 2 GB (4096), 9 GB (16384) and 35 GB (65536). `fetch` never keeps
> the (much larger) raw TSVs on disk.

### Build

```bash
scripts/slurm/build.sh
```

This configures the `cuda-euler` preset on the login node (a few seconds; it
downloads GoogleTest, and compute nodes may not have internet access), then
submits `scripts/slurm/build.sbatch` to compile on a compute node. Compiling
there keeps long builds off the login node and makes `-march=native` target
the compute nodes' CPU. Extra arguments go to `sbatch`, e.g.
`scripts/slurm/build.sh -c 16`.

The build job's ID is printed; queue runs behind it so they start only if the
build succeeds:

```bash
sbatch --dependency=afterok:<jobid> --gres=gpu:1 scripts/slurm/run.sbatch cuda 1024 120
```

The build log goes to `sdnn-build-<jobid>.out`. To rebuild after code changes
without reconfiguring, `sbatch scripts/slurm/build.sbatch`.

### Run one backend

```bash
sbatch [-c CPUS] [--gres=gpu:1] scripts/slurm/run.sbatch BACKEND [SIZE] [LAYERS] [THREADS] [CSV]
```

| Argument | Default |
| -------- | ------- |
| `BACKEND` | required: `serial`, `openmp` or `cuda` |
| `SIZE` | `1024` |
| `LAYERS` | `120` |
| `THREADS` | the CPUs allocated with `-c` (must not exceed them) |
| `CSV` | `results/euler.csv` |

```bash
sbatch              scripts/slurm/run.sbatch serial 1024 120
sbatch -c 16        scripts/slurm/run.sbatch openmp 1024 120 16
sbatch --gres=gpu:1 scripts/slurm/run.sbatch cuda   1024 120
```

Each job appends one row to the CSV (with a header if the file is new) and
writes its log to `sdnn-run-<jobid>.out`. The job fails if the result does not
match the truth. For OpenMP runs, set `OMP_SCHEDULE` (e.g. `dynamic,64`) before
`sbatch`. The CSV does not record it, but the job log does.

### Unit tests on a GPU

```bash
sbatch --dependency=afterok:<build jobid> scripts/slurm/test.sbatch
```

Runs the whole `sdnn_tests` suite, CUDA included, on a GPU node. Every backend
preset (`cuda`, `cuda_compact8`, ...) is checked against the truth data, so
adding a preset is enough to test a new optimization. The job fails if any test
fails, and its log goes to `sdnn-test-<jobid>.out`. Narrow it with
`GTEST_FILTER` exported before `sbatch`, e.g. `GTEST_FILTER='*cuda*:*Cuda*'`.

### CPU benchmark and schedule sweep

```bash
sbatch scripts/slurm/bench.sbatch
```

Runs the unit tests for the CPU backends, checks `serial` and `openmp` against
the truth, then sweeps OpenMP schedules and thread counts. Results go to
`results/<jobid>/sweep.csv` and `summary.txt`. Override with `SIZE`, `DEPTHS`,
`THREADS`, `SCHEDULES` and `REPS` exported before `sbatch`; see the header of
`scripts/slurm/bench.sbatch`.

> [!WARNING]
> `cuda-euler` uses `-march=native`, so CPU code is tuned for the node that
> compiled it. The build job records that node's CPU model in
> `build/cuda-euler/build-cpu.txt`, and `run.sbatch` and `bench.sbatch` warn
> when they land on a different one. If they do, check whether the partition
> mixes CPU types (`sinfo -N -o "%N %P %c"`, `scontrol show node <name>`) and
> pin the build and runs to one type with `--constraint` or `--nodelist`.

## Adding Backends

A backend is a function with signature

```cpp
std::vector<std::int32_t> fn(const sdnn::Dataset &dataset, int layers,
                             const sdnn::InferOptions &options);
```

that runs `layers` layers over `dataset.images` and returns the sorted,
0-indexed rows that are still active. 

For each layer, `Y = min(max(Y W + bias, 0), ymax)`, where `bias` is added only to entries
that are nonzero in `Y W`.

To add it to the project,
1. Declare it in `include/sdnn/backend.hpp`.
2. Register it in `backends()` in `src/backends.cpp`.
3. Add its source to `src/CMakeLists.txt`.

## Adding an optimization

Optimizations are options of an existing backend, not new backends, so they
share its code, tests and benchmark path.

1. Add a field to the backend's options struct (e.g. `CudaOptions`) in
   `include/sdnn/config.hpp`, defaulting to the unoptimized behavior.
2. Give it a key in `set_option` in `src/config.cpp`, prefixed with the
   backend's `option_group` (e.g. `cuda.`), so `--set` and sweeps can reach
   it.
3. Optionally add a named preset to `backends()`. Every preset is checked
   against the truth data by `BackendTest`.
4. Branch on the option in host code. If it changes what a kernel does, make
   the variant a template parameter of the kernel in `src/cuda/kernels.cu` and
   pick the instantiation on the host, so inner loops carry no runtime
   branches. Launch template kernels from `kernels.cu` (see
   `launch_ell_relu`); nvcc can't launch them from another file.
5. A new layer kernel must support `launch_ell_relu`'s input row map and
   `RowSummary`, or compaction and dedup won't work with it.
