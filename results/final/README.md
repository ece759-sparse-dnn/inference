# Final Euler results

Every configuration in `scripts/matrix/ablation.txt` at 1024 and 4096 neurons
and 120, 480 and 1920 layers, built from the commit that added this directory
before its presets were merged into one shared definition (same option
values). `node.txt` says `commit: unknown` because the tree was copied to
Euler without `.git`. All 84 runs are `pass=true`, all on an NVIDIA RTX 4000 Ada
Generation (not the slower RTX 4000 SFF Ada that shares Euler's GPU nodes).

Each subdirectory is one job: a part of `scripts/matrix/ablation.txt` small
enough for Euler's 30-minute limit, saved as the `.txt` file inside it. To
rerun one:

```bash
REQUIRE_GPU="NVIDIA RTX 4000 Ada Generation" RESULTS_DIR=results/final/n1024 \
  sbatch scripts/slurm/matrix.sbatch results/final/n1024/n1024.txt
```

with `REPEAT=3` for `n4096-deep-a` and `n4096-deep-b` (one baseline run at
4096 × 1920 takes about two minutes) and the default 5 otherwise.
`ablation.md` is

```bash
python3 scripts/ablation_table.py results/final/n* > results/final/ablation.md
```

The other directories hold what `scripts/plot_results.py` reads and writes
(commands in the main README's Results section):

- `rows/`: active images and distinct rows after every layer, from
  `scripts/row_profile.py` (checked against the truth at 120/480/1920 layers).
- `profile/`: `cuda_best` per-layer GPU time at 1920 layers from an nsys trace
  (`scripts/nsys_layers.py`), `ncu` memory traffic of layer 2 at 4096 neurons
  for K = 1 and 8, and how many cache lines each layer's gathers touch
  (`scripts/gather_spread.py`, from the weights alone). The GPU measurements
  ran on the same RTX 4000 Ada (`node.txt`).
- `figures/`: the plots.
