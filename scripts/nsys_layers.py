#!/usr/bin/env python3
"""Per-layer GPU time from an `nsys stats --report cuda_gpu_trace` CSV.

Takes the last LAYERS layer-kernel launches (the timed run) and writes, per
layer: the layer kernel's time, the wall time until the next layer's kernel
starts (so dedup and compaction count toward the layer before them), and the
layer kernel's grid size.

Uses only the standard library so it runs on a bare cluster python3.

Usage: nsys_layers.py TRACE.csv LAYERS OUT.csv
"""

import csv
import sys


def main():
    trace, layers, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    with open(trace, newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["Start (ns)"]))
    starts = [i for i, r in enumerate(rows) if "ell_relu" in r["Name"]]
    if len(starts) < layers:
        sys.exit(f"{trace}: {len(starts)} layer launches, expected {layers}")
    starts = starts[-layers:]

    result = []
    for n, i in enumerate(starts):
        r = rows[i]
        start, duration = int(r["Start (ns)"]), int(r["Duration (ns)"])
        nxt = int(rows[starts[n + 1]]["Start (ns)"]) if n + 1 < layers else None
        result.append(
            {
                "layer": n + 1,
                "kernel_us": duration / 1e3,
                "wall_us": ((nxt if nxt else start + duration) - start) / 1e3,
                "kernel": "warp" if "warp" in r["Name"] else "thread",
                "grid": f"{r['GrdX']}x{r['GrdY']}",
            }
        )
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()
