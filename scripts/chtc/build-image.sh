#!/bin/bash
# Build sdnn.def into an Apptainer image, test it, and move it into /staging.
#
# Run at the prompt of the interactive build job from
# scripts/chtc/submit.sh image, which transfers this script and sdnn.def and
# sets SDNN_STAGING / SDNN_SIF.
#
# Usage: ./build-image.sh [STAGING [SIF]]
set -euo pipefail

staging=${1:-${SDNN_STAGING:?usage: build-image.sh STAGING [SIF]}}
sif=${2:-${SDNN_SIF:-sdnn.sif}}
staging=${staging%/}

# Keep apptainer's layer cache and temp files in job scratch, not /tmp.
export APPTAINER_TMPDIR=$PWD/.apptainer-tmp APPTAINER_CACHEDIR=$PWD/.apptainer-cache
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

apptainer build "$sif" sdnn.def
apptainer test "$sif"

# Keep the previous image so a bad rebuild can be rolled back by hand.
[[ -f $staging/$sif ]] && mv "$staging/$sif" "$staging/$sif.prev"
mv "$sif" "$staging/$sif"
ls -lh "$staging/$sif"
echo "done; exit this job to release the build node"
