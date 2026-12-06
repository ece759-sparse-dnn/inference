# Ladder: cumulative optimization steps for the presentation

Each step adds one idea to the step before it, unlike `ablation.txt`, which
toggles one optimization at a time against a fixed baseline or `cuda_best`.

| step | configuration |
|---|---|
| v0 | `serial` |
| v1 | `openmp` |
| v2 | `cuda` |
| v3 | v2 + thread coarsening, K = 8 |
| v4 | v3 + compaction after layer 8 and every 8 layers, on the GPU |
| v5 | `cuda_coarse_dedup`: row dedup every layer instead of v4's compaction (dead images are all-zero rows, so dedup removes them too), plus the few-row kernel |
| v6 | `cuda_best`: v5 + GPU setup |

Each file is one Euler job under the 30-minute limit (estimates from
`results/final/euler/` medians, warmup 1 + repeat 5):

| file | runs | estimate |
|---|---|---|
| `cpu.txt` | v0, v1 at 1024 × 120 | unknown: serial has never been timed in a matrix |
| `n1024.txt` | v2–v6 at 1024 × 120/480/1920 | ~3 min |
| `n4096-shallow.txt` | v2–v6 at 4096 × 120/480 | ~6 min |
| `n4096-deep.txt` | v2–v6 at 4096 × 1920 | ~18 min |

```bash
for part in n1024 n4096-shallow n4096-deep; do
  REQUIRE_GPU="NVIDIA RTX 4000 Ada Generation" RESULTS_DIR=results/final/euler/ladder/$part \
    sbatch scripts/slurm/matrix.sbatch scripts/matrix/ladder/$part.txt
done
# CPU steps: request the cores OpenMP should use, and set the schedule explicitly
OMP_SCHEDULE=static REQUIRE_GPU="NVIDIA RTX 4000 Ada Generation" \
  RESULTS_DIR=results/final/euler/ladder/cpu \
  sbatch -c 16 scripts/slurm/matrix.sbatch scripts/matrix/ladder/cpu.txt
```

Copy each part's matrix file into its results directory, as
`results/final/euler/n*/` does, so the directory records what it ran.
