# Final CHTC results

Every configuration in `scripts/matrix/a100.txt` at 1024, 4096 and 16384
neurons, and `cuda_best` with and without dedup at 65536, each at 120, 480 and
1920 layers. All on an NVIDIA A100-SXM4-80GB (`results/node.txt` in each
directory; `matrix/node.txt` can't see the GPU), built from commit afd7960 on
branch `a100-bench`, which adds only that matrix and a `REPEAT` option for CHTC
jobs to #43. Times are medians after one warmup run: 5 runs each, 3 at 65536.

Every recorded run is `pass=true`. At 16384 the 9 runs with the tiled kernel
and K = 4 stopped at the start, because the tile (256 KB) doesn't fit in the
A100's shared memory (`n16384/results/matrix/failures.csv`).

The 65536 jobs ran without a matrix file; their `bench.csv` and `phases.csv`
are saved here as `matrix/runs.csv` and `matrix/phases.csv`, the same formats,
so the scripts read every directory the same way. Their dedup-off
configuration uses K = 8, which is not the best K everywhere: without dedup,
K = 1 (`cuda_compact8+cuda.compact_every=8`) has the lower kernel time at 16384
neurons and 480 or 1920 layers.

Compare small optimizations by kernel time. Upload time varies between runs of
the same configuration and hides them in end-to-end time: at 65536 x 1920 the
same weights took 5 s to upload in one job and 14 s in the other.

`ablation.md` is

```bash
python3 scripts/ablation_table.py results/final/chtc/*/results/matrix \
  --matrix scripts/matrix/a100.txt > results/final/chtc/ablation.md
```
