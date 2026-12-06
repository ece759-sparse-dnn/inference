"""How scattered each layer's input gathers are.

For each of the first LAYERS layers: when a warp of 32 consecutive neurons
loads its t-th inputs (one ELL slot), how many distinct 128-byte lines of an
activation row it touches, averaged over warps and slots. 1 means the warp's
loads fall in one line; 32 means every lane hits its own line.

Usage, from python/:
    uv run python ../scripts/gather_spread.py SIZE LAYERS OUT.csv
"""

import csv
import sys

import numpy as np
from sdnn_tools import dataset as ds

WARP = 32
FLOATS_PER_LINE = 32  # 128-byte line of float32


def main():
    size, layers, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    data = ds.load(size)
    rows = []
    for i in range(layers):
        wt = data.layer(i).T.tocsr()  # row j: the inputs of output neuron j
        wt.sort_indices()  # the ELL slot order
        lines = wt.indices.reshape(size, -1) // FLOATS_PER_LINE
        per_warp = [
            len(np.unique(lines[w : w + WARP, t]))
            for w in range(0, size, WARP)
            for t in range(lines.shape[1])
        ]
        rows.append(
            {
                "neurons": size,
                "layer": i + 1,
                "lines_per_warp": f"{np.mean(per_warp):.2f}",
            }
        )
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
