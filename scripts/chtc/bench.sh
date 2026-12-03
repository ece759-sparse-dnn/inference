#!/bin/bash
# CHTC job: build for this node's GPU, run unit tests, benchmark one size.
#
# Runs inside the sdnn.def container in the job's scratch directory; submitted
# by scripts/chtc/submit.sh bench SIZE. Building here (not in a separate job)
# keeps -march=native and the CUDA arch matched to the node that runs it.
#
# Usage: bench.sh SIZE OUT_TAR
# Environment (set by bench.sub): DEPTHS, REPS, BACKENDS, SDNN_ARGS, SDNN_COMMIT,
# and MATRIX: if set, space-separated matrix files (scripts/bench_matrix.py)
# run at SIZE instead of the BACKENDS x DEPTHS loop; results go to
# results/matrix/ (SDNN_ARGS doesn't apply; --set flags go in the matrix files)
#
# If a compare-*.tar was transferred (submit.sh COMPARE=REV), it is built too
# and the matrix runs with both builds interleaved on this GPU; results/matrix/
# summary.txt then ends with a then-vs-now table. COMPARE_COMMIT names it.
#
# run_one below is the only place that knows sdnn_run's command line; update
# it when that CLI changes. SDNN_ARGS is appended verbatim to every run.
set -euo pipefail

size=${1:?usage: bench.sh SIZE OUT_TAR}
out_tar=${2:?usage: bench.sh SIZE OUT_TAR}
depths=${DEPTHS:-120}
reps=${REPS:-3}
backends=${BACKENDS:-cuda}
read -ra sdnn_args <<< "${SDNN_ARGS:-}"
cpus=${_CONDOR_REQUEST_CPUS:-$(nproc)}

section() { printf '\n==== %s ====\n' "$*"; }

scratch=$PWD
results=$scratch/results
mkdir -p "$results"

# Always ship back whatever results exist, even if a step fails; HTCondor
# holds the job if a listed output file is missing.
trap 'tar -cf "$scratch/$out_tar" -C "$scratch" results' EXIT

mkdir -p data
tar -xf sdnn-bin-neuron*.tar -C data
rm -f sdnn-bin-neuron*.tar
tar -xf sdnn-*.tar
rm -f sdnn-*.tar
compare=
if compgen -G 'compare-*.tar' > /dev/null; then
  tar -xf compare-*.tar  # unpacks to compare/
  rm -f compare-*.tar
  compare=$scratch/compare
fi
export SDNN_DATA_DIR=$scratch/data
[[ -f $SDNN_DATA_DIR/bin/neuron$size/.done ]] || { echo "error: no dataset for $size" >&2; exit 1; }

cd sdnn
build=build/cuda-chtc
bin=$build/apps/sdnn_run

# GPU name and driver. Some nodes don't bind nvidia-smi into the container;
# then read them from the machine ad HTCondor gives every job.
gpu_info() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  elif [[ -r ${_CONDOR_MACHINE_AD:-} ]]; then
    sed -nE 's/^GPUs_(DeviceName|GlobalMemoryMb|DriverVersion) = //p' "$_CONDOR_MACHINE_AD" |
      tr -d '"' | paste -sd ',' -
  else
    echo unknown
  fi
}

section "node"
{
  echo "host:    $(hostname)"
  echo "commit:  ${SDNN_COMMIT:-unknown}"
  echo "cpu:     $(lscpu | sed -n 's/^Model name: *//p')"
  echo "cpus:    $cpus"
  echo "gpu:     $(gpu_info)"
  # The image's CUDA; the gpu line's driver must support at least this
  echo "cuda:    $(nvcc --version | sed -n 's/^Cuda compilation tools, //p')"
  echo "size:    $size   depths: $depths   reps: $reps   backends: $backends"
  echo "args:    ${sdnn_args[*]:-none}"
  echo "compare: ${COMPARE_COMMIT:-none}"
} | tee "$results/node.txt"

section "build"
cmake --preset cuda-chtc -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build --preset cuda-chtc -j "$cpus"

compare_args=()
summary_args=()
if [[ -n $compare ]]; then
  section "build compare (${COMPARE_COMMIT:-unknown})"
  (cd "$compare" &&
    cmake --preset cuda-chtc -DCMAKE_CUDA_ARCHITECTURES=native &&
    cmake --build --preset cuda-chtc -j "$cpus")
  compare_args=(--compare-to "$compare/$bin")
  summary_args=(--compare "$results/matrix/compare")
fi

section "unit tests"
"$build/tests/sdnn_tests" | tee "$results/tests.txt"

# One benchmark run: run_one BACKEND DEPTH
run_one() {
  "$bin" --backend "$1" --size "$size" --layers "$2" \
    --csv "$results/bench.csv" --phases "$results/phases.csv" \
    "${sdnn_args[@]}"
}

if [[ -n ${MATRIX:-} ]]; then
  section "matrix"
  # The container's Python comes from uv; it has no system python3.
  py=$(uv python find 3.12)
  mkdir -p "$results/matrix"
  status=0
  # shellcheck disable=SC2086  # MATRIX is a space-separated list of files
  "$py" scripts/bench_matrix.py "$bin" "$results/matrix" $MATRIX --sizes "$size" \
    --warmup "${WARMUP:-1}" --repeat "${REPEAT:-5}" "${compare_args[@]}" || status=$?
  "$py" scripts/summarize_matrix.py "$results/matrix" "${summary_args[@]}" 2>&1 |
    tee "$results/matrix/summary.txt" || status=1
  exit "$status"
fi

section "benchmark"
export OMP_NUM_THREADS=$cpus OMP_PROC_BIND=close OMP_PLACES=cores
for backend in $backends; do
  for depth in $depths; do
    for r in $(seq "$reps"); do
      echo "-- $backend layers=$depth rep=$r"
      run_one "$backend" "$depth" | tail -1
    done
  done
done

section "done"
echo "results: $results/bench.csv"
