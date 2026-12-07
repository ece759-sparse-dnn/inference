# CHTC

Everything goes through `scripts/chtc/submit.sh`, run from the repo root on a
CHTC access point. Jobs run committed code only (`git archive HEAD`).

| Kind | Interactive | What it does | Output |
| ---- | :---------: | ------------ | ------ |
| `image` | yes | builds `sdnn.def` into an Apptainer image | `$SDNN_STAGING/$SDNN_SIF` (default `sdnn-cu128.sif`) |
| `data SIZE...` | no | `sdnn-tools fetch` + tar | `$SDNN_STAGING/sdnn-bin-neuronSIZE-vN.tar` |
| `bench SIZE...` | no | builds for the node's GPU, runs unit tests, benchmarks | `chtc-out/results/results-SIZE-*.tar` |
| `shell [SIZE]` | yes | GPU node with the code (and dataset) transferred | — |

Logs go to `chtc-out/logs/`.

## From an empty account

1. **Clone into `/home`** on the access point and point the scripts at staging:
   ```bash
   git clone https://github.com/ece759-sparse-dnn/inference ~/inference && cd ~/inference
   echo 'export SDNN_STAGING=/staging/u/<netid>' >> ~/.bashrc && source ~/.bashrc
   ```
2. **Build the image** (once or whenever `sdnn.def` changes):
   ```bash
   scripts/chtc/submit.sh image
   ./build-image.sh        # at the job's prompt, then `exit`
   ```
3. **Fetch datasets** (one time per size and `BIN_VERSION`):
   ```bash
   scripts/chtc/submit.sh data 1024 4096 16384 65536
   condor_q                # wait for them to finish
   ```
4. **Benchmark:**
   ```bash
   scripts/chtc/submit.sh bench 1024 4096
   tar -xf chtc-out/results/results-1024-<cluster>.0.tar -C chtc-out/results
   ```
   Each results tar holds `node.txt`, `tests.txt`, `bench.csv` and `phases.csv`.

## Bench options

Set these as environment variables when calling `submit.sh bench`:

| Variable | Default | |
| -------- | ------- | - |
| `DEPTHS` | `120 480 1920` | layer counts |
| `REPS` | `3` | runs per (backend, depth) |
| `BACKENDS` | `cuda` | `sdnn_run --backend` values |
| `CPUS` | `8` | requested CPUs, also `OMP_NUM_THREADS` |
| `SDNN_ARGS` | — | extra `sdnn_run` flags, appended verbatim (no single quotes) |
| `MATRIX` | — | matrix files to run instead of `BACKENDS` × `DEPTHS` (see the main README) |
| `WARMUP`, `REPEAT` | `1`, `5` | with `MATRIX`: warmup and timed runs per configuration (`REPS` applies only without `MATRIX`) |
| `COMPARE` | — | with `MATRIX`: also build this git revision and run both builds interleaved in the same job, e.g. `origin/main` |

```bash
DEPTHS=1920 SDNN_ARGS="--set KEY=VALUE --warmup 1" scripts/chtc/submit.sh bench 65536
COMPARE=origin/main MATRIX=scripts/matrix/smoke.txt scripts/chtc/submit.sh bench 1024   # this commit vs main, one GPU
scripts/chtc/submit.sh bench 4096 -- -a 'gpus_minimum_capability = 9.0'   # raw condor_submit args
```

**When `sdnn_run`'s CLI changes:** new flags can be passed through `SDNN_ARGS`
with no other edits. If existing flags are renamed or removed, update
`run_one()` in `bench.sh`, which is the only place that builds the command
line. Try new options in a `shell` job first.

## Interactive GPU shell

```bash
scripts/chtc/submit.sh shell 1024
# at the prompt:
tar -xf sdnn-*.tar
mkdir -p data && tar -xf sdnn-bin-neuron*.tar -C data
export SDNN_DATA_DIR=$PWD/data && cd sdnn
cmake --preset cuda-chtc -DCMAKE_CUDA_ARCHITECTURES=native && cmake --build --preset cuda-chtc
./build/cuda-chtc/apps/sdnn_run --backend cuda --size 1024 --layers 120
```

Anything left in the job's scratch directory is deleted when you `exit`.

## Housekeeping

- **Resource requests** are per-size tables at the top of `submit.sh`. The
  container image is copied into each job's scratch directory, so its size is
  added to every disk request automatically. Check
  what a job actually used with
  `condor_history <job> -af RequestDisk DiskUsage RequestMemory MemoryUsage`.
- **Changing the `.npy` format:** bump `BIN_VERSION` in
  `python/src/sdnn_tools/constants.py` and re-run `data`. Old tars stay in
  staging under the previous version number until you delete them.
- **Staging use:** the converted tars total about 47 GB for all four sizes.
  Each image adds a few GB; delete old ones once no job uses them.
- **Rebuilding the image:** use a new name, never the same file:
  `SDNN_SIF=sdnn-cu128-v2.sif scripts/chtc/submit.sh image`, then submit with
  that `SDNN_SIF` (or update the default in `submit.sh`). Jobs fetch the image
  through OSDF, which caches by path, so an image replaced in place can reach
  nodes stale and fail with "checksum mismatch"; `build-image.sh` refuses to
  overwrite for that reason.
- **Held jobs:** `condor_q -hold -af HoldReason` shows why a job was held.
