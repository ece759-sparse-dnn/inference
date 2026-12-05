"""Active images and distinct rows after each layer of an official network.

Follows sdnn_tools.reference.layer_step, but computes each distinct row once
and remembers which images share it: images with equal rows get equal
outputs. Rows are grouped by a hash of their (column, value bits) entries
and then compared exactly. The active images are checked against every truth
category depth along the way.

Usage, from python/:
    uv run python ../scripts/row_profile.py SIZE LAYERS OUT.csv
"""

import csv
import sys

import numpy as np
from sdnn_tools import dataset as ds

M1, M2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


def mix64(x):
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * M1
    x = (x ^ (x >> np.uint64(27))) * M2
    return x ^ (x >> np.uint64(31))


def dedup(y):
    """@returns (distinct nonzero rows of y, row of each input row or -1)"""
    # SpGEMM output need not have sorted column indices, and equal rows must
    # compare equal entry by entry.
    y = y.copy()
    y.sort_indices()
    nnz = np.diff(y.indptr)
    keep = np.flatnonzero(nnz)
    with np.errstate(over="ignore"):
        bits = y.data.astype(np.float32).view(np.uint32).astype(np.uint64)
        h = mix64((y.indices.astype(np.uint64) << np.uint64(32)) | bits)
        sig = np.zeros(y.shape[0], np.uint64)
        if y.nnz:
            sig[keep] = np.add.reduceat(h, y.indptr[keep])
    remap = np.full(y.shape[0], -1, np.int64)
    heads = []
    for r in keep[np.lexsort((nnz[keep], sig[keep]))]:
        if heads:
            h0 = heads[-1]
            a = slice(y.indptr[h0], y.indptr[h0 + 1])
            b = slice(y.indptr[r], y.indptr[r + 1])
            if (
                sig[h0] == sig[r]
                and nnz[h0] == nnz[r]
                and np.array_equal(y.indices[a], y.indices[b])
                and np.array_equal(y.data[a], y.data[b])
            ):
                remap[r] = len(heads) - 1
                continue
        heads.append(r)
        remap[r] = len(heads) - 1
    return y[np.array(heads, dtype=np.int64)], remap


def main():
    size, layers, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    data = ds.load(size)
    y, row_of_image = dedup(data.images)
    rows = []

    def record(layer):
        rows.append(
            {
                "neurons": size,
                "layer": layer,
                "active_images": int(np.count_nonzero(row_of_image >= 0)),
                "distinct_rows": y.shape[0],
            }
        )

    record(0)
    for i in range(layers):
        z = y @ data.layer(i)
        z.eliminate_zeros()
        z.data += data.bias
        np.clip(z.data, 0, data.ymax, out=z.data)
        z.eliminate_zeros()
        y, remap = dedup(z)
        alive = row_of_image >= 0
        row_of_image[alive] = remap[row_of_image[alive]]
        record(i + 1)
        if i + 1 in data.categories:
            active = np.flatnonzero(row_of_image >= 0)
            if not np.array_equal(active, data.categories[i + 1]):
                sys.exit(f"{size} after {i + 1} layers: active rows differ from truth")
            print(f"{size} after {i + 1} layers: {len(active)} active, PASS")

    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
