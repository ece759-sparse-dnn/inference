#!/usr/bin/env bash
# Sort CHTC bench results (chtc-out/results/results-SIZE-CLUSTER.PROC.tar)
# into results/final/chtc/MATRIX/nSIZE/, where MATRIX is the matrix file the
# job ran (scaling, scaling-baseline, ladder, ...).
#
# Usage, from the repo root, on the access point or after copying
# chtc-out/results/ to a laptop checkout:
#   scripts/chtc/collect.sh            list each tar and where it would go
#   scripts/chtc/collect.sh --apply    unpack the ones marked "ok"
#
# A tar is skipped when its job ran without MATRIX, on a GPU other than
# $GPU (default NVIDIA A100-SXM4-80GB), or when an older tar maps to the same
# directory as a newer one (the highest cluster wins). An existing destination
# is never overwritten; remove it first to redo it.
#
# Each destination holds the matrix results as scripts/slurm/matrix.sbatch
# lays them out (node.txt, runs.csv, phases.csv, summary.csv, ...), plus
# job.txt (bench.sh's node section: GPU, commit, CPU count) and tests.txt.
set -euo pipefail
cd "$(dirname "$0")/../.."

die() { echo "error: $*" >&2; exit 1; }

apply=0
case ${1:-} in
  --apply) apply=1 ;;
  "") ;;
  *) die "usage: scripts/chtc/collect.sh [--apply]" ;;
esac

want_gpu=${GPU:-NVIDIA A100-SXM4-80GB}
out=results/final/chtc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

shopt -s nullglob
tars=(chtc-out/results/results-*.tar)
(( ${#tars[@]} )) || die "no chtc-out/results/results-*.tar"

# Newest cluster first, so the first tar claiming a destination wins.
mapfile -t tars < <(printf '%s\n' "${tars[@]}" |
  sed -E 's/.*-([0-9]+)\.[0-9]+\.tar$/\1 &/' | sort -rn | cut -d' ' -f2-)

declare -A claimed
printf '%-34s %-28s %-8s %-5s %s\n' TAR DESTINATION COMMIT FAILS STATUS
for tar in "${tars[@]}"; do
  name=$(basename "$tar" .tar)
  dir=$tmp/$name
  mkdir -p "$dir"
  tar -xf "$tar" -C "$dir"
  r=$dir/results

  gpu=$(sed -n 's/^gpu: *//p' "$r/node.txt" 2>/dev/null | cut -d, -f1)
  commit=$(sed -n 's/^commit: *//p' "$r/node.txt" 2>/dev/null)
  size=$(sed -nE 's/^size: *([0-9]+).*/\1/p' "$r/node.txt" 2>/dev/null)
  # bench_matrix.py records its command line, which names the matrix file
  matrix=$(sed -n 's/^command: //p' "$r/matrix/node.txt" 2>/dev/null |
    grep -oE '[^ /]+\.txt' | head -1 | sed 's/\.txt$//' || true)
  fails=0
  [[ -f $r/matrix/failures.csv ]] && fails=$(( $(wc -l < "$r/matrix/failures.csv") - 1 ))
  dest=${matrix:+$matrix/n$size}

  status=ok
  if [[ -z $matrix ]]; then status="skip: not a matrix job"
  elif [[ $gpu != "$want_gpu" ]]; then status="skip: gpu $gpu"
  elif [[ -n ${claimed[$dest]:-} ]]; then status="skip: older than ${claimed[$dest]}"
  elif [[ -e $out/$dest ]]; then status="skip: $out/$dest exists"
  elif [[ ! -f $r/matrix/summary.csv ]]; then status="skip: no summary.csv"
  fi
  [[ $status == ok && $fails != 0 ]] && status="ok (CHECK failures.csv)"
  [[ $status == ok* ]] && claimed[$dest]=$name

  printf '%-34s %-28s %-8s %-5s %s\n' "$name" "${dest:--}" "${commit:--}" "$fails" "$status"

  if (( apply )) && [[ $status == ok* ]]; then
    mkdir -p "$out/$dest"
    cp -R "$r/matrix/." "$out/$dest/"
    cp "$r/node.txt" "$out/$dest/job.txt"
    [[ -f $r/tests.txt ]] && cp "$r/tests.txt" "$out/$dest/"
  fi
done

(( apply )) && echo "unpacked into $out/" || echo "dry run; rerun with --apply to unpack"
