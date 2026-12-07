# Final CHTC results

Every run is on one GPU model, an NVIDIA A100-SXM4-80GB (pinned with
`require_gpus = DeviceName == "NVIDIA A100-SXM4-80GB"`), and every run is
`pass=true`. Each directory is one HTCondor job, unpacked from its
`results-SIZE-CLUSTER.0.tar` by `scripts/chtc/collect.sh`. `job.txt` records
the job's GPU, commit and CPU count, and `tests.txt` its unit tests (all
passed). The matrix the job ran is the `.txt` file inside it.

| Directory | Matrix | Commit | Cluster | CPUs | Runs per config |
|---|---|---|---|---|---|
| `scaling/n1024`, `n4096`, `n16384`, `n65536` | `scaling.txt` | 1d746b4 | 9287528–31 | 8 | 1 warmup + 5 |
| `scaling-baseline/n65536` | `scaling-baseline.txt` | 1d746b4 | 9287535 | 8 | 1 warmup + 3 (one 65536 × 1920 run takes 31 minutes) |
| `ladder/n1024`, `n4096` | `ladder.txt` | dd78f63 | 9290454–55 | 16 | 1 warmup + 5 |

The two commits build the same code (dd78f63 changes only scripts), so the
ladder chart combines both jobs: `ladder/` measured the steps `scaling/`
didn't (serial, OpenMP and coarsening + compaction).

Phases are medians in `phases_summary.csv`. In `cuda` and the host-setup
configurations, `convert` is the host CSR-to-ELL conversion, which grows with
the number of layers and runs on the job's 8 CPUs; `cuda_best` does it on the
GPU.

`figures/` is written by `scripts/plot_presentation.py` (commands in its
docstring).
