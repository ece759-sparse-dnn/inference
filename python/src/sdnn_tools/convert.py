import argparse as ap
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import scipy as sp

from . import constants, layout

Source = Path | BinaryIO
"""A TSV on disk, or a binary stream of one (e.g. from a download)."""

LayerArrays = tuple[np.memmap, np.memmap, np.memmap]


def read_tsv(source: Source, *, names: list[str], types) -> pd.DataFrame:
    """Create DataFrame from TSV."""
    return pd.read_csv(
        source, sep="\t", header=None, names=names, dtype=types, engine="pyarrow"
    )


def read_triplets(source: Source) -> pd.DataFrame:
    """Create DataFrame from COO-style TSV."""
    return read_tsv(
        source,
        names=["src", "dst", "val"],
        types={"src": np.int32, "dst": np.int32, "val": np.float32},
    )


def read_triplets_chunked(source: Source) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a COO-style TSV in blocks, without holding the whole text in memory."""
    reader = pacsv.open_csv(
        source,
        read_options=pacsv.ReadOptions(column_names=["src", "dst", "val"]),
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(
            column_types={"src": pa.int32(), "dst": pa.int32(), "val": pa.float32()}
        ),
    )
    batches = list(reader)
    if not batches:
        raise ValueError("empty triplet TSV")
    table = pa.Table.from_batches(batches)
    del batches
    return tuple(table.column(name).to_numpy() for name in ("src", "dst", "val"))


def layer_tsvs(size: int) -> list[tuple[int, Path]]:
    """(layer number, path) of each layer TSV on disk, sorted by layer number."""
    pattern = re.compile(rf"n{size}-l(\d+)\.tsv")
    numbered = []
    for path in layout.raw_layers_dir(size).iterdir():
        if match := pattern.fullmatch(path.name):
            numbered.append((int(match.group(1)), path))
    numbered.sort()
    return numbered


def layer_to_csr(
    df: pd.DataFrame, size: int, nnz_per_row: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a layer's DataFrame to CSR format."""
    orig = df.shape[0]
    df = df.drop_duplicates(subset=["src", "dst"])
    if df.shape[0] != orig:
        raise ValueError(f"layer for size {size} has duplicate rows")

    coo = sp.sparse.coo_array(
        (df["val"].to_numpy(), (df["src"].to_numpy() - 1, df["dst"].to_numpy() - 1)),
        shape=(size, size),
    )
    csr = coo.tocsr()
    csr.sort_indices()
    diff = np.diff(csr.indptr)
    if not np.all(diff == nnz_per_row):
        raise ValueError(f"layer for size {size} does not have {nnz_per_row} nnz/row")

    return (
        csr.indptr.astype(np.int32, casting="same_value"),
        csr.indices.astype(np.int32, casting="same_value"),
        csr.data.astype(np.float32, casting="same_value"),
    )


def open_layer_arrays(size: int, num_layers: int, nnz_per_row: int) -> LayerArrays:
    """Create the (indptr, indices, values) .npy files as writable memmaps."""
    nnz = size * nnz_per_row
    dest = layout.bin_network_dir(size)
    open_memmap = np.lib.format.open_memmap
    return (
        open_memmap(
            dest / "weights_indptr.npy", "w+", np.int32, (num_layers, size + 1)
        ),
        open_memmap(dest / "weights_indices.npy", "w+", np.int32, (num_layers, nnz)),
        open_memmap(dest / "weights_values.npy", "w+", np.float32, (num_layers, nnz)),
    )


def write_layers(
    arrays: LayerArrays,
    layers: Iterable[tuple[int, Source]],
    size: int,
    nnz_per_row: int,
) -> int:
    """Write (layer number, TSV) pairs, in any order, into their memmap rows.

    Every layer 1..L must appear exactly once, where L is the number of rows
    the memmaps were created with.
    """
    indptr, indices, values = arrays
    num_layers = indptr.shape[0]
    seen = np.zeros(num_layers, dtype=bool)

    for count, (layer, source) in enumerate(layers, start=1):
        if not 1 <= layer <= num_layers:
            raise ValueError(f"layer {layer} for size {size} not in 1..{num_layers}")
        if seen[layer - 1]:
            raise ValueError(f"layer {layer} for size {size} appears twice")
        i = layer - 1
        indptr[i], indices[i], values[i] = layer_to_csr(
            read_triplets(source), size, nnz_per_row
        )
        seen[i] = True
        if count % 100 == 0 or count == num_layers:
            print(f"  layers {size}: {count}/{num_layers}", end="\r", flush=True)
    print()

    if not seen.all():
        missing = np.flatnonzero(~seen) + 1
        raise ValueError(f"size {size} is missing layers {missing[:10].tolist()}...")
    for mapped_array in arrays:
        mapped_array.flush()
    return num_layers


def convert_images(size: int, source: Source | None = None) -> int:
    """Serialize MNIST TSV into CSR format .npy files."""
    if source is None:
        source = layout.raw_images_tsv(size)
    src, dst, val = read_triplets_chunked(source)
    num_images = int(src.max())
    coo = sp.sparse.coo_array((val, (src - 1, dst - 1)), shape=(num_images, size))
    del src, dst, val
    csr = coo.tocsr()
    del coo
    csr.sort_indices()

    dest = layout.bin_network_dir(size)
    np.save(
        dest / "images_indptr.npy", csr.indptr.astype(np.int32, casting="same_value")
    )
    np.save(
        dest / "images_indices.npy", csr.indices.astype(np.int32, casting="same_value")
    )
    np.save(
        dest / "images_values.npy", csr.data.astype(np.float32, casting="same_value")
    )
    print(f"  images {size}: {num_images} images, {csr.nnz} nonzeros")
    return num_images


def category_tsvs(size: int) -> list[tuple[int, Path]]:
    """(depth, path) of each category TSV on disk."""
    pattern = re.compile(rf"neuron{size}-l(\d+)-categories\.tsv")
    return [
        (int(match.group(1)), path)
        for path in sorted(layout.raw_categories_dir().iterdir())
        if (match := pattern.fullmatch(path.name))
    ]


def convert_categories(
    size: int, num_images: int, sources: Iterable[tuple[int, Source]] | None = None
) -> list[int]:
    """Serialize (depth, category TSV) pairs into .npy files."""
    if sources is None:
        sources = category_tsvs(size)
    dest = layout.bin_network_dir(size)
    depths = []
    for depth, source in sources:
        rows = read_tsv(source, names=["row"], types={"row": np.int32})["row"]
        rows = rows.to_numpy() - 1
        if rows.size and (rows.min() < 0 or rows.max() >= num_images):
            raise ValueError(f"categories {size}-{depth} has rows outside the images")
        np.save(dest / f"categories_l{depth}.npy", rows)
        depths.append(depth)
    depths.sort()
    print(f"  categories {size}: depths {depths}")
    return depths


def finalize(
    size: int,
    *,
    num_layers: int,
    num_images: int,
    depths: list[int],
    bias: float,
    nnz_per_row: int,
    ymax: float,
) -> None:
    """Write meta.json, then the .done marker that says the dataset is complete."""
    meta = {
        "version": constants.BIN_VERSION,
        "neurons": size,
        "layers": num_layers,
        "nnz_per_layer": size * nnz_per_row,
        "images": num_images,
        "category_depths": depths,
        "bias": bias,
        "ymax": ymax,
    }
    (layout.bin_network_dir(size) / "meta.json").write_text(json.dumps(meta, indent=2))
    layout.bin_marker(size).touch()


def convert_dataset(
    size: int,
    *,
    bias: float,
    nnz_per_row: int = constants.NNZ_PER_ROW,
    ymax: float = constants.YMAX,
    force: bool = False,
) -> None:
    """Serialize one dataset (layers, images, categories) into <data>/bin/neuron{size}."""
    if not layout.raw_layers_marker(size).exists():
        print(f"  dataset {size}: not downloaded")
        return
    marker = layout.bin_marker(size)
    if marker.exists() and not force:
        print(f"  dataset {size}: already converted")
        return
    marker.unlink(missing_ok=True)

    tsvs = layer_tsvs(size)
    arrays = open_layer_arrays(size, len(tsvs), nnz_per_row)
    num_layers = write_layers(arrays, tsvs, size, nnz_per_row)
    del arrays
    num_images = convert_images(size)
    depths = convert_categories(size, num_images)

    finalize(
        size,
        num_layers=num_layers,
        num_images=num_images,
        depths=depths,
        bias=bias,
        nnz_per_row=nnz_per_row,
        ymax=ymax,
    )


def convert(config: ap.Namespace) -> None:
    """Serialize datasets into .npy formats."""
    for size in config.s:
        convert_dataset(size, bias=constants.BIAS[size], force=config.force)
