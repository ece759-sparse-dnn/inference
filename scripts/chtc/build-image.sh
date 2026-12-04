#!/bin/bash
# Build sdnn.def into an Apptainer image, test it, and move it into /staging.
#
# Run at the prompt of the interactive build job from
# scripts/chtc/submit.sh image, which transfers this script and sdnn.def and
# sets SDNN_STAGING / SDNN_SIF.
#
# Usage: ./build-image.sh [STAGING [SIF]]
#
# Never replaces an existing image: jobs fetch it through OSDF, which caches
# files by path, so nodes could keep getting the old image under the same
# name (and fail its checksum). Give each rebuild a new name, e.g.
#   SDNN_SIF=sdnn-cu128-v2.sif scripts/chtc/submit.sh image
# then submit jobs with the same SDNN_SIF, or change submit.sh's default.
set -euo pipefail

staging=${1:-${SDNN_STAGING:?usage: build-image.sh STAGING [SIF]}}
sif=${2:-${SDNN_SIF:-sdnn-cu128.sif}}
staging=${staging%/}
[[ ! -e $staging/$sif ]] ||
  { echo "error: $staging/$sif exists; build under a new SDNN_SIF name" >&2; exit 1; }

# Keep apptainer's layer cache and temp files in job scratch, not /tmp.
export APPTAINER_TMPDIR=$PWD/.apptainer-tmp APPTAINER_CACHEDIR=$PWD/.apptainer-cache
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

apptainer build "$sif" sdnn.def
apptainer test "$sif"

mv "$sif" "$staging/$sif"
ls -lh "$staging/$sif"
echo "done; exit this job to release the build node"
