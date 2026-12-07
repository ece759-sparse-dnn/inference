# Final CHTC results

Every run is on one GPU model, an NVIDIA A100-SXM4-80GB, and every recorded
run is `pass=true`. Each directory is one HTCondor job, laid out like
`results/final/euler/`: the matrix results (`summary.csv`,
`phases_summary.csv`, `runs.csv`, `phases.csv`, `node.txt`, and the matrix
file that ran) with `job.txt`, the job's own record of GPU, commit and CPU
count (`node.txt` comes from inside the container and can't see the GPU).
`scripts/chtc/collect.sh` unpacks new jobs into this layout.

| Directory | What it holds | Matrix | Commit | CPUs | Timed runs |
|---|---|---|---|---|---|
| `a100/n1024`, `n4096`, `n16384` | every configuration in the ablation, plus the best configuration without dedup | `a100.txt` | afd7960 | 8 | 5 |
| `a100/n65536-best`, `n65536-dedup-off` | `cuda_best` with and without dedup | none (see below) | afd7960 | 8 | 3 |
| `scaling/n1024` … `n65536` | the ladder's GPU steps: `cuda` (to 16384), K = 8, `cuda_coarse_dedup`, `cuda_best` | `scaling.txt` | 1d746b4 | 8 | 5 |
| `scaling-baseline/n65536` | `cuda` (one run at 1920 layers takes 31 minutes) | `scaling-baseline.txt` | 1d746b4 | 8 | 3 |
| `ladder/n1024`, `n4096` | the ladder steps `scaling/` lacks: serial and OpenMP (1024 × 120 only) and K = 8 + compaction | `ladder.txt` | dd78f63 | 16 | 5 |

Each configuration also had one warmup run. afd7960 (branch `a100-bench`),
1d746b4 and dd78f63 differ only in scripts and matrix files: `src/`,
`include/`, `apps/` and `tests/` are identical, so the directories can be
compared with each other. Where they overlap (`cuda`, K = 8 and `cuda_best` at
every size), kernel times agree within 1%.

**Compare small optimizations by kernel time** (layers + compact + dedup
phases). Upload time varies between jobs of the same configuration and hides
them in end-to-end time: overlapping configurations differ by up to 30% end to
end, all of it in upload, and at 65536 × 1920 the same weights took 5 s to
upload in one job and 14 s in another.

Notes:

- At 16384 the 9 runs with the tiled kernel and K = 4 stopped at the start,
  because the tile (256 KB) doesn't fit in the A100's 162 KB of shared memory
  (`a100/n16384/failures.csv`).
- The two `a100/n65536-*` jobs ran without a matrix file. Their `bench.csv`
  and `phases.csv` are saved as `runs.csv` and `phases.csv`, the same
  formats, so the scripts read every directory the same way.
- The best configuration without dedup uses K = 8, which is not the best K
  everywhere: without dedup, K = 1 (`cuda_compact8+cuda.compact_every=8`) has
  the lower kernel time at 16384 neurons and 480 or 1920 layers. K = 8 is
  also slower than K = 1 for plain `cuda` at 16384 and 65536
  (`figures/coarsening.png`).
- OpenMP in `ladder/n1024` is 32× faster than serial with 16 CPUs requested;
  the job didn't record how many threads OpenMP used.

`ablation.md` is

```bash
python3 scripts/ablation_table.py results/final/chtc/a100/n* \
  --matrix scripts/matrix/a100.txt > results/final/chtc/ablation.md
```

`figures/` is written by `scripts/plot_presentation.py` (commands in its
docstring).
