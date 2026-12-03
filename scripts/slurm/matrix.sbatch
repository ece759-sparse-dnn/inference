#!/bin/bash -l
#SBATCH --job-name=sdnn-matrix
#SBATCH --partition=instruction        # check the exact name with `sinfo`
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=sdnn-matrix-%j.out

# Benchmark every configuration in one or more matrix files on one GPU, then
# summarize. See scripts/bench_matrix.py for the matrix format.
#
# Usage, from the repo root (build first with scripts/slurm/build.sh):
#   sbatch scripts/slurm/matrix.sbatch scripts/matrix/smoke.txt
#   sbatch scripts/slurm/matrix.sbatch scripts/matrix/baseline.txt scripts/matrix/ablation.txt
#
# Results go to results/<jobid>/ (runs.csv, phases.csv, failures.csv,
# summary.txt, summary.csv, node.txt). Optional overrides (export before sbatch):
#   WARMUP=1  REPEAT=5  ROUNDS=1  RESULTS_DIR=results/myrun
#   SDNN_BUILD_DIR=build/cuda-euler
set -euo pipefail

die() { echo "error: $*" >&2; exit 1; }

cd "${SLURM_SUBMIT_DIR:?submit this with sbatch from the repo root}"
export SDNN_DATA_DIR=${SDNN_DATA_DIR:-$PWD/data}
(( $# )) || die "usage: sbatch scripts/slurm/matrix.sbatch MATRIX..."

build=${SDNN_BUILD_DIR:-build/cuda-euler}
bin=$build/apps/sdnn_run
results=${RESULTS_DIR:-results/${SLURM_JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}}

source scripts/slurm/env.sh
[[ -x $bin ]] || die "$bin not found; run scripts/slurm/build.sh first"
[[ -n ${CUDA_VISIBLE_DEVICES:-} ]] || echo "warning: no GPU visible; CUDA runs will fail" >&2
mkdir -p "$results"

status=0
python3 scripts/bench_matrix.py "$bin" "$results" "$@" \
  --warmup "${WARMUP:-1}" --repeat "${REPEAT:-5}" --rounds "${ROUNDS:-1}" || status=$?
python3 scripts/summarize_matrix.py "$results" 2>&1 | tee "$results/summary.txt" || status=1
exit "$status"
