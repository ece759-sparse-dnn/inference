"""Download and serialize datasets in one pass, without writing raw TSVs."""

import argparse as ap
import gzip
import tarfile
import zlib

import requests
import urllib3

from . import constants, convert, download, layout

TRANSIENT_ERRORS = (
    requests.RequestException,
    urllib3.exceptions.HTTPError,
    ConnectionError,
    TimeoutError,
    EOFError,
    tarfile.ReadError,
    gzip.BadGzipFile,
    zlib.error,
)
"""Errors from a dropped or corrupted transfer, worth restarting the download for."""


def fetch_dataset(
    size: int,
    *,
    bias: float,
    num_layers: int = max(constants.DEPTHS),
    nnz_per_row: int = constants.NNZ_PER_ROW,
    ymax: float = constants.YMAX,
) -> None:
    """Stream one dataset from the challenge URLs into <data>/bin/neuron{size}."""
    layout.bin_marker(size).unlink(missing_ok=True)

    with download.stream_images(size=size) as images:
        num_images = convert.convert_images(size, images)
    depths = convert.convert_categories(
        size, num_images, download.stream_categories(size=size)
    )
    arrays = convert.open_layer_arrays(size, num_layers, nnz_per_row)
    num_layers = convert.write_layers(
        arrays, download.stream_layers(size=size), size, nnz_per_row
    )
    del arrays

    convert.finalize(
        size,
        num_layers=num_layers,
        num_images=num_images,
        depths=depths,
        bias=bias,
        nnz_per_row=nnz_per_row,
        ymax=ymax,
    )


def fetch(config: ap.Namespace) -> None:
    """Download and serialize datasets, retrying a size from scratch on failure."""
    for size in config.s:
        if layout.bin_marker(size).exists() and not config.force:
            print(f"  dataset {size}: already converted")
            continue
        for attempt in range(1, config.retries + 2):
            try:
                fetch_dataset(size, bias=constants.BIAS[size])
                break
            except TRANSIENT_ERRORS as err:
                if attempt > config.retries:
                    raise
                print(
                    f"\n  dataset {size}: attempt {attempt} failed ({err!r}), retrying"
                )
