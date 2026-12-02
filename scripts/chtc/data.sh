#!/bin/bash
# CHTC job: fetch (streamed download + convert) one size, then pack
# bin/neuronSIZE into a tar.
#
# Runs inside the sdnn.def container in the job's scratch directory; submitted
# by scripts/chtc/submit.sh data SIZE. fetch never writes raw TSVs, so peak
# disk is the converted dataset plus the tar while it is being packed.
#
# Usage: data.sh SIZE BIN_VERSION
set -euo pipefail

size=${1:?usage: data.sh SIZE BIN_VERSION}
bin_version=${2:?usage: data.sh SIZE BIN_VERSION}
out=$PWD/sdnn-bin-neuron$size-v$bin_version.tar

tar -xf sdnn-*.tar
rm -f sdnn-*.tar
export SDNN_DATA_DIR=$PWD/data

# Keep uv's cache and temp files in job scratch, which counts toward
# request_disk. The image's default can fall back to the node's small /tmp.
export UV_CACHE_DIR=$PWD/.uv-cache TMPDIR=$PWD/.tmp
mkdir -p "$TMPDIR"

echo "host: $(hostname)"
echo "size: $size   bin version: $bin_version"
echo

sdnn_tools() {
  uv run --locked --no-dev --project sdnn/python sdnn-tools --data-dir "$SDNN_DATA_DIR" "$@"
}

sdnn_tools fetch -s "$size"
[[ -f $SDNN_DATA_DIR/bin/neuron$size/.done ]] || { echo "error: conversion didn't finish" >&2; exit 1; }

# The Python environment is no longer needed; free its disk before packing.
rm -rf "$UV_CACHE_DIR" "$TMPDIR" sdnn/python/.venv

# --remove-files deletes each file once it's in the tar, so peak disk is one
# copy of the converted data plus the largest file (~16 GB for 65536).
tar -cf "$out" --remove-files -C "$SDNN_DATA_DIR" "bin/neuron$size"

echo
ls -lh "$out"
