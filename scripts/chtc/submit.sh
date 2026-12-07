#!/bin/bash
# Package the current commit and submit CHTC jobs.
#
# Usage, from the repo root on the access point (the repo must live in /home):
#   scripts/chtc/submit.sh image                                  (interactive)
#   scripts/chtc/submit.sh data  SIZE... [-- CONDOR_SUBMIT_ARGS...]
#   scripts/chtc/submit.sh bench SIZE... [-- CONDOR_SUBMIT_ARGS...]
#   scripts/chtc/submit.sh shell [SIZE]  [-- CONDOR_SUBMIT_ARGS...] (interactive)
#
#   image  build scripts/chtc/sdnn.def into $SDNN_STAGING/$SDNN_SIF
#   data   fetch SIZE into $SDNN_STAGING/sdnn-bin-neuronSIZE-vN.tar
#   bench  build on the GPU node, run unit tests, benchmark SIZE
#   shell  GPU node with the code (and SIZE's dataset, if given) transferred
#   SIZE   1024 | 4096 | 16384 | 65536
#
# Required: SDNN_STAGING, your /staging directory (e.g. /staging/u/username).
# Optional: SDNN_SIF (image name in SDNN_STAGING, default sdnn-cu128.sif;
#           a rebuilt image needs a new name, see build-image.sh)
#   bench only: DEPTHS="120 480 1920"  REPS=3  BACKENDS="cuda"  CPUS=8
#               SDNN_ARGS="--set KEY=VALUE --warmup 1"  (extra sdnn_run flags,
#               no single quotes)
#               MATRIX="scripts/matrix/baseline.txt ..."  run these matrix
#               files at each SIZE instead of BACKENDS x DEPTHS (see
#               scripts/bench_matrix.py)
#               WARMUP=1  REPEAT=5  with MATRIX: bench_matrix.py --warmup and
#               --repeat (REPS applies only without MATRIX)
#               COMPARE=REV  with MATRIX: also build git revision REV (e.g.
#               origin/main) in the same job and run the matrix with both
#               builds interleaved, for a then-vs-now table on one GPU
#   shell only: CPUS=8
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
[[ $kind =~ ^(image|data|bench|shell)$ ]] ||
  die "usage: scripts/chtc/submit.sh image|data|bench|shell [SIZE...] [-- ARGS...]"
shift

sizes=()
while (( $# )) && [[ $1 != -- ]]; do sizes+=("$1"); shift; done
[[ ${1:-} == -- ]] && shift
case $kind in
  image) (( ${#sizes[@]} == 0 )) || die "image takes no sizes" ;;
  shell) (( ${#sizes[@]} <= 1 )) || die "shell takes at most one size" ;;
  *)     (( ${#sizes[@]} )) || die "no sizes given" ;;
esac

staging=${SDNN_STAGING:?set SDNN_STAGING to your /staging directory, e.g. /staging/u/username}
staging=${staging%/}
sif=${SDNN_SIF:-sdnn-cu128.sif}
[[ $PWD == /home/* ]] || echo "warning: CHTC expects jobs to be submitted from /home, not $PWD" >&2
[[ -d $staging ]] || die "no $staging; request a /staging directory from CHTC first"
command -v condor_submit >/dev/null 2>&1 || die "condor_submit not found; run this on a CHTC access point"
mkdir -p chtc-out/src chtc-out/logs chtc-out/results

if [[ $kind == image ]]; then
  echo "starting interactive build job; at its prompt run: ./build-image.sh"
  exec condor_submit -i -a "staging = $staging" -a "sif = $sif" "$@" scripts/chtc/image.sub
fi

[[ -f $staging/$sif ]] || die "no image at $staging/$sif; run: scripts/chtc/submit.sh image"

bin_version=$(sed -n 's/^BIN_VERSION: int = \([0-9]*\).*/\1/p' python/src/sdnn_tools/constants.py)
[[ -n $bin_version ]] || die "couldn't read BIN_VERSION from python/src/sdnn_tools/constants.py"
data_tar() { echo "sdnn-bin-neuron$1-v$bin_version.tar"; }

# Per-size resources. Disk/memory are estimates; check real usage after a run
# with: condor_history <job> -af RequestDisk DiskUsage RequestMemory MemoryUsage
# Disk tables are GB for the job's own files only: data jobs stream with
# `sdnn-tools fetch`, so ~2x the converted size (bin + tar while packing).
# disk() adds the container image, which HTCondor copies into job scratch,
# plus room for the build tree / uv environment.
declare -A data_disk=([1024]=2 [4096]=6 [16384]=22 [65536]=54)
declare -A data_mem=([1024]=4GB [4096]=4GB [16384]=8GB [65536]=16GB)
declare -A bench_disk=([1024]=2 [4096]=6 [16384]=22 [65536]=70)
# At 1920 layers every layer's CSR weights stay on the host (~8 GB at 16384,
# ~32 GB at 65536), plus a host ELL copy as large with cuda.setup=host;
# 48 GB was exceeded at 65536.
declare -A bench_mem=([1024]=4GB [4096]=8GB [16384]=48GB [65536]=128GB)
sif_gb=$(( ($(stat -c %s "$staging/$sif") + (1 << 30) - 1) >> 30 ))
disk() { echo "$(( $1 + sif_gb + 2 ))GB"; }

for size in "${sizes[@]}"; do
  [[ -n ${data_disk[$size]:-} ]] || die "unsupported size $size (supported: ${!data_disk[*]})"
  if [[ $kind != data && ! -f $staging/$(data_tar "$size") ]]; then
    die "no $staging/$(data_tar "$size"); run: scripts/chtc/submit.sh data $size"
  fi
done

[[ ${SDNN_ARGS:-} != *"'"* ]] || die "SDNN_ARGS can't contain single quotes (HTCondor environment quoting)"
[[ -z ${COMPARE:-} || $kind == bench ]] || die "COMPARE only applies to bench"
[[ -z ${COMPARE:-} || -n ${MATRIX:-} ]] || die "COMPARE needs MATRIX (the configurations to compare)"

[[ -z $(git status --porcelain --untracked-files=no) ]] ||
  echo "warning: uncommitted changes are NOT included; jobs run HEAD" >&2
commit=$(git rev-parse --short HEAD)
code=chtc-out/src/sdnn-$commit.tar
[[ -f $code ]] || git archive --prefix=sdnn/ -o "$code" HEAD

compare_commit= compare_input=
if [[ -n ${COMPARE:-} ]]; then
  compare_commit=$(git rev-parse --short "$COMPARE^{commit}" 2>/dev/null) ||
    die "COMPARE=$COMPARE is not a git revision (try git fetch)"
  compare_tar=chtc-out/src/compare-$compare_commit.tar
  [[ -f $compare_tar ]] ||
    git archive --prefix=compare/ -o "$compare_tar" "$compare_commit"
  compare_input=", $compare_tar"
  echo "comparing with $COMPARE ($compare_commit) in the same job"
fi

common=(
  -a "staging = $staging"
  -a "sif = $sif"
)

if [[ $kind == shell ]]; then
  inputs=$code disk=$(disk 6) memory=8GB
  if (( ${#sizes[@]} )); then
    size=${sizes[0]}
    inputs+=", osdf:///chtc$staging/$(data_tar "$size")"
    disk=$(disk "${bench_disk[$size]}") memory=${bench_mem[$size]}
  fi
  echo "starting interactive GPU job, commit=$commit; see scripts/chtc/shell.sub for setup"
  exec condor_submit -i "${common[@]}" \
    -a "inputs = $inputs" -a "disk = $disk" -a "memory = $memory" \
    -a "cpus = ${CPUS:-8}" "$@" scripts/chtc/shell.sub
fi

for size in "${sizes[@]}"; do
  args=(
    "${common[@]}"
    -a "code = $code"
    -a "bin_version = $bin_version"
    -a "size = $size"
  )
  if [[ $kind == data ]]; then
    args+=(-a "disk = $(disk "${data_disk[$size]}")" -a "memory = ${data_mem[$size]}")
  else
    args+=(
      -a "commit = $commit"
      -a "disk = $(disk "${bench_disk[$size]}")"
      -a "memory = ${bench_mem[$size]}"
      -a "cpus = ${CPUS:-8}"
      -a "depths = ${DEPTHS:-120 480 1920}"
      -a "reps = ${REPS:-3}"
      -a "backends = ${BACKENDS:-cuda}"
      -a "sdnn_args = ${SDNN_ARGS:-}"
      -a "matrix = ${MATRIX:-}"
      -a "warmup = ${WARMUP:-1}"
      -a "repeat = ${REPEAT:-5}"
      -a "compare_commit = $compare_commit"
      -a "compare_input = $compare_input"
    )
  fi
  echo "submitting $kind size=$size commit=$commit"
  condor_submit "${args[@]}" "$@" "scripts/chtc/$kind.sub"
done
