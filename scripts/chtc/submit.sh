#!/bin/bash
# Package the current commit and submit CHTC jobs, one per size.
#
# Usage, from the repo root on the access point (the repo must live in /home):
#   scripts/chtc/submit.sh data  SIZE... [-- CONDOR_SUBMIT_ARGS...]
#   scripts/chtc/submit.sh bench SIZE... [-- CONDOR_SUBMIT_ARGS...]
#
#   data   download + convert SIZE into $SDNN_STAGING/sdnn-bin-neuronSIZE-vN.tar
#   bench  build on the GPU node, run unit tests, benchmark SIZE
#   SIZE   1024 | 4096 | 16384 | 65536
#
# Required: SDNN_STAGING, your /staging directory (e.g. /staging/u/username),
#   holding the image built from scripts/chtc/sdnn.def.
# Optional: SDNN_SIF (image name in SDNN_STAGING, default sdnn.sif)
#   bench only: DEPTHS="120 480 1920"  REPS=3  BACKENDS="cuda"  CPUS=8
#
# Arguments after -- go to condor_submit, e.g.
#   scripts/chtc/submit.sh bench 4096 -- -a 'gpus_minimum_capability = 9.0'
#
# Only committed code is packaged (git archive HEAD), so every result maps to
# a commit. Logs go to chtc-out/logs, bench results to chtc-out/results.
set -euo pipefail
cd "$(dirname "$0")/../.."

die() { echo "error: $*" >&2; exit 1; }

kind=${1:-}
[[ $kind == data || $kind == bench ]] || die "usage: scripts/chtc/submit.sh data|bench SIZE... [-- ARGS...]"
shift

sizes=()
while (( $# )) && [[ $1 != -- ]]; do sizes+=("$1"); shift; done
[[ ${1:-} == -- ]] && shift
(( ${#sizes[@]} )) || die "no sizes given"

staging=${SDNN_STAGING:?set SDNN_STAGING to your /staging directory, e.g. /staging/u/username}
staging=${staging%/}
sif=${SDNN_SIF:-sdnn.sif}
[[ $PWD == /home/* ]] || echo "warning: CHTC expects jobs to be submitted from /home, not $PWD" >&2
[[ -f $staging/$sif ]] || die "no image at $staging/$sif; build scripts/chtc/sdnn.def and copy it there"
command -v condor_submit >/dev/null 2>&1 || die "condor_submit not found; run this on a CHTC access point"

bin_version=$(sed -n 's/^BIN_VERSION: int = \([0-9]*\).*/\1/p' python/src/sdnn_tools/constants.py)
[[ -n $bin_version ]] || die "couldn't read BIN_VERSION from python/src/sdnn_tools/constants.py"

# Per-size resources. Disk/memory are estimates; check real usage after a run
# with: condor_history <job> -af RequestDisk DiskUsage RequestMemory MemoryUsage
# data jobs stream with `sdnn-tools fetch`, so disk is ~2x the converted size
# (bin + tar while packing), not raw TSVs + bin.
declare -A data_disk=([1024]=4GB [4096]=8GB [16384]=24GB [65536]=56GB)
declare -A data_mem=([1024]=4GB [4096]=4GB [16384]=8GB [65536]=16GB)
declare -A bench_disk=([1024]=4GB [4096]=8GB [16384]=24GB [65536]=72GB)
declare -A bench_mem=([1024]=4GB [4096]=8GB [16384]=24GB [65536]=48GB)

for size in "${sizes[@]}"; do
  [[ -n ${data_disk[$size]:-} ]] || die "unsupported size $size (supported: ${!data_disk[*]})"
  if [[ $kind == bench && ! -f $staging/sdnn-bin-neuron$size-v$bin_version.tar ]]; then
    die "no $staging/sdnn-bin-neuron$size-v$bin_version.tar; run: scripts/chtc/submit.sh data $size"
  fi
done

[[ -z $(git status --porcelain --untracked-files=no) ]] ||
  echo "warning: uncommitted changes are NOT included; jobs run HEAD" >&2
commit=$(git rev-parse --short HEAD)
mkdir -p chtc-out/src chtc-out/logs chtc-out/results
code=chtc-out/src/sdnn-$commit.tar
[[ -f $code ]] || git archive --prefix=sdnn/ -o "$code" HEAD

for size in "${sizes[@]}"; do
  args=(
    -a "staging = $staging"
    -a "sif = $sif"
    -a "code = $code"
    -a "commit = $commit"
    -a "size = $size"
    -a "bin_version = $bin_version"
  )
  if [[ $kind == data ]]; then
    args+=(-a "disk = ${data_disk[$size]}" -a "memory = ${data_mem[$size]}")
  else
    args+=(
      -a "disk = ${bench_disk[$size]}"
      -a "memory = ${bench_mem[$size]}"
      -a "cpus = ${CPUS:-8}"
      -a "depths = ${DEPTHS:-120 480 1920}"
      -a "reps = ${REPS:-3}"
      -a "backends = ${BACKENDS:-cuda}"
    )
  fi
  echo "submitting $kind size=$size commit=$commit"
  condor_submit "${args[@]}" "$@" "scripts/chtc/$kind.sub"
done
