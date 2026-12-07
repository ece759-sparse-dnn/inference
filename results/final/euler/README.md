# Final Euler results

Every configuration in `scripts/matrix/ablation.txt` at 1024 and 4096 neurons
and 120, 480 and 1920 layers. The `n*/` directories (84 runs) were built from
the commit that added this directory, before its presets were merged into one
shared definition (same option values). `tiled/` (27 runs) holds the tiled
kernel lines, a few more tile sizes, and `cuda_best` again for comparison,
built from main after the tiled kernel (#42) was merged; its `cuda_best` runs
are within 1% of `n*/`. `dedup-off/` (12 runs) is the best configuration
without dedup, built from the same tree as `tiled/`. `node.txt` says `commit: unknown` because the tree was
copied to Euler without `.git`. All runs are `pass=true`, all on an NVIDIA RTX
4000 Ada Generation (not the slower RTX 4000 SFF Ada that shares Euler's GPU
nodes).

Each of `n*/`, `tiled/` and `dedup-off/` is one job, small enough for Euler's 30-minute
limit, with its matrix saved as the `.txt` file inside it. To rerun one:

```bash
REQUIRE_GPU="NVIDIA RTX 4000 Ada Generation" RESULTS_DIR=results/final/euler/n1024 \
  sbatch scripts/slurm/matrix.sbatch results/final/euler/n1024/n1024.txt
```

with `REPEAT=3` for `n4096-deep-a` and `n4096-deep-b` (one baseline run at
4096 × 1920 takes about two minutes) and the default 5 otherwise.
`ablation.md` is

```bash
python3 scripts/ablation_table.py results/final/euler/n* results/final/euler/tiled \
  > results/final/euler/ablation.md
```

which takes `cuda_best` from `n*/`, the first directories listed.

The other directories hold what `scripts/plot_results.py` reads and writes
(commands in the main README's Results section):

- `rows/`: active images and distinct rows after every layer, from
  `scripts/row_profile.py` (checked against the truth at 120/480/1920 layers).
- `profile/`: `cuda_best` per-layer GPU time at 1920 layers from an nsys trace
  (`scripts/nsys_layers.py`), `ncu` memory traffic of layer 2 at 4096 neurons
  for K = 1 and 8, and how many cache lines each layer's gathers touch
  (`scripts/gather_spread.py`, from the weights alone). The GPU measurements
  ran on the same RTX 4000 Ada (`node.txt`).
- `openmp/`: the OpenMP schedule and thread sweep at 1024 × 120 on one Euler
  node, 48 CPUs (24 cores, two hardware threads each), with the serial backend
  for reference:

  ```bash
  REPS=3 SCHEDULES="static dynamic,1 dynamic,64 guided" THREADS="1 4 8 16 24 32 48" \
    RESULTS_DIR=results/final/euler/openmp sbatch --cpus-per-task=48 scripts/slurm/bench.sbatch
  ```

  `summary.txt` is `scripts/summarize_sweep.py`'s output; every run is
  `pass=true`.
- `figures/`: the plots.
