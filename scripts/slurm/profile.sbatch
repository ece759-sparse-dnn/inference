#!/bin/bash -l
#SBATCH --job-name=sdnn-profile
#SBATCH --partition=instruction        # check the exact name with `sinfo`
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=sdnn-profile-%j.out

# Profile one configuration with Nsight Compute (one layer kernel, in detail)
# and Nsight Systems (the whole run's timeline).
#
# Usage, from the repo root (build first with scripts/slurm/build.sh):
#   sbatch scripts/slurm/profile.sbatch BACKEND SIZE LAYERS [--set KEY=VALUE]...
#   sbatch scripts/slurm/profile.sbatch cuda 1024 120
#   sbatch scripts/slurm/profile.sbatch cuda 1024 120 --set cuda.images_per_thread=4
#
# Writes to results/profile-<jobid>/:
#   ncu-<label>.ncu-rep, ncu-<label>.csv   one layer kernel: throughput (speed
#                                          of light), memory traffic, L2 hit
#                                          rate, occupancy
#   nsys-<label>.nsys-rep, nsys-<label>.txt  timeline + kernel/copy summary
# Open the .ncu-rep / .nsys-rep files in the Nsight GUIs on your laptop.
#
# Optional overrides (export before sbatch):
#   TOOLS="ncu nsys"   which profilers to run
#   KERNEL=regex:relu  which kernel ncu profiles (regex on the kernel name)
#   SKIP=10            matching launches to skip first: launch N is layer N+1,
#                      so pick one after compaction to profile compacted rows
#   RESULTS_DIR=results/myprofile  SDNN_BUILD_DIR=build/cuda-euler
#
# If ncu fails with ERR_NVGPUCTRPERM, the node doesn't allow non-admin access
# to performance counters; ask the admins or use CHTC.
set -euo pipefail

die() { echo "error: $*" >&2; exit 1; }

cd "${SLURM_SUBMIT_DIR:?submit this with sbatch from the repo root}"
export SDNN_DATA_DIR=${SDNN_DATA_DIR:-$PWD/data}
(( $# >= 3 )) || die "usage: sbatch scripts/slurm/profile.sbatch BACKEND SIZE LAYERS [--set KEY=VALUE]..."
backend=$1 size=$2 layers=$3
shift 3

build=${SDNN_BUILD_DIR:-build/cuda-euler}
bin=$build/apps/sdnn_run
results=${RESULTS_DIR:-results/profile-${SLURM_JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}}
tools=${TOOLS:-ncu nsys}

source scripts/slurm/env.sh
[[ -x $bin ]] || die "$bin not found; run scripts/slurm/build.sh first"
mkdir -p "$results"

# A filename-safe label, e.g. cuda+cuda.images_per_thread=4_1024x120
label=$backend
for arg in "$@"; do [[ $arg == --set ]] || label+="+$arg"; done
label=${label//[^A-Za-z0-9+=._-]/_}_${size}x${layers}

run=("$bin" --backend "$backend" "$@" --size "$size" --layers "$layers")
export OMP_NUM_THREADS=1

echo "host:   $(hostname)"
echo "gpu:    $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1 || echo unknown)"
echo "run:    ${run[*]}"
echo "output: $results"

if [[ " $tools " == *" ncu "* ]]; then
  echo; echo "==== ncu ===="
  ncu --kernel-name "${KERNEL:-regex:relu}" --launch-skip "${SKIP:-10}" --launch-count 1 \
    --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --section MemoryWorkloadAnalysis_Chart --section Occupancy --section LaunchStats \
    -f -o "$results/ncu-$label" "${run[@]}"
  ncu --import "$results/ncu-$label.ncu-rep" --csv --page details > "$results/ncu-$label.csv"
fi

if [[ " $tools " == *" nsys "* ]]; then
  echo; echo "==== nsys ===="
  # One warmup run so the timeline also shows a steady-state run.
  nsys profile --trace=cuda,nvtx --force-overwrite=true \
    -o "$results/nsys-$label" "${run[@]}" --warmup 1
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
    "$results/nsys-$label.nsys-rep" | tee "$results/nsys-$label.txt"
fi
