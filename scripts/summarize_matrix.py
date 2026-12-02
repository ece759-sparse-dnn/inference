#!/usr/bin/env python3
"""Summarize bench_matrix.py results.

For each dataset (neurons x layers), prints every configuration's median
seconds and edges/s, its speedup over the baseline configuration, and its
speedup over its parent: the preset a `--set` run started from, so
`cuda+cuda.compact_every=8` is compared with `cuda`. That parent column is
the ablation table: baseline + X when the parent is the baseline, and
best - X when the parent is the best preset and X turns something off.

Then prints the median milliseconds of each phase per configuration.

Configurations with any failing run (pass=false) are left out of every
table and listed at the end, and the script exits 1.

Also writes summary.csv and phases_summary.csv next to the first input, for
plotting.

Uses only the standard library so it runs on a bare cluster python3.

Usage: summarize_matrix.py RESULTS_DIR... [--baseline NAME]
"""

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def parent(label):
    return label.split("+", 1)[0]


def fmt_ratio(num, den):
    return f"{num / den:.2f}x" if num is not None and den else "-"


def table(header, rows):
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = lambda cells: "  ".join(
        str(c).ljust(w) if i == 0 else str(c).rjust(w)
        for i, (c, w) in enumerate(zip(cells, widths)))
    print(line(header))
    print(line(["-" * w for w in widths]))
    for row in rows:
        print(line(row))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", type=Path,
                        help="directories written by bench_matrix.py")
    parser.add_argument("--baseline", default="cuda",
                        help="configuration every speedup is relative to (default cuda)")
    args = parser.parse_args()

    runs = [r for d in args.results for r in read_csv(d / "runs.csv")]
    phases = [r for d in args.results for r in read_csv(d / "phases.csv")]
    if not runs:
        print("no runs.csv rows found", file=sys.stderr)

    failed = {(r["neurons"], r["layers"], r["backend"])
              for r in runs if r["pass"] != "true"}

    seconds = defaultdict(list)  # (neurons, layers, backend) -> [s]
    for r in runs:
        key = (r["neurons"], r["layers"], r["backend"])
        if key not in failed:
            seconds[key].append(float(r["seconds"]))

    edges = {}  # (neurons, layers) -> edges per inference
    for r in runs:
        edges[(r["neurons"], r["layers"])] = (
            float(r["edges_per_second"]) * float(r["seconds"]))

    phase_ms = defaultdict(list)  # (neurons, layers, backend, phase) -> [ms]
    phase_order = {}
    for r in phases:
        key = (r["neurons"], r["layers"], r["backend"])
        if key in failed:
            continue
        phase_order.setdefault(r["phase"], len(phase_order))
        phase_ms[(*key, r["phase"])].append(float(r["ms"]))

    datasets = sorted({(n, l) for n, l, _ in seconds}, key=lambda k: (int(k[0]), int(k[1])))
    summary_rows, phase_rows = [], []

    for neurons, layers in datasets:
        configs = sorted(b for n, l, b in seconds if (n, l) == (neurons, layers))
        median = {b: statistics.median(seconds[(neurons, layers, b)]) for b in configs}
        base = median.get(args.baseline)

        print(f"\n=== {neurons} neurons x {layers} layers ===")
        rows = []
        for b in sorted(configs, key=lambda b: median[b]):
            s = median[b]
            eps = edges[(neurons, layers)] / s
            par = parent(b)
            vs_parent = fmt_ratio(median.get(par), s) if par != b else "-"
            rows.append([b, f"{s * 1e3:.1f}", f"{eps:.3e}", fmt_ratio(base, s),
                         vs_parent, len(seconds[(neurons, layers, b)])])
            summary_rows.append({
                "neurons": neurons, "layers": layers, "backend": b,
                "seconds": s, "edges_per_second": eps,
                "speedup_vs_baseline": base / s if base else "",
                "speedup_vs_parent": median[par] / s if par != b and par in median else "",
                "runs": len(seconds[(neurons, layers, b)]),
            })
        table(["config", "ms", "edges/s", f"vs {args.baseline}", "vs parent", "runs"], rows)

        names = sorted({p for (n, l, b, p) in phase_ms if (n, l) == (neurons, layers)},
                       key=phase_order.get)
        if names:
            print(f"\nmedian ms per phase")
            rows = []
            for b in sorted(configs, key=lambda b: median[b]):
                cells = [b]
                for p in names:
                    values = phase_ms.get((neurons, layers, b, p))
                    if values:
                        m = statistics.median(values)
                        cells.append(f"{m:.1f}")
                        phase_rows.append({"neurons": neurons, "layers": layers,
                                           "backend": b, "phase": p, "median_ms": m})
                    else:
                        cells.append("-")
                rows.append(cells)
            table(["config", *names], rows)

    out = args.results[0]
    for name, rows in (("summary.csv", summary_rows), ("phases_summary.csv", phase_rows)):
        if rows:
            with open(out / name, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    if summary_rows:
        print(f"\nwrote {out / 'summary.csv'}" +
              (f" and {out / 'phases_summary.csv'}" if phase_rows else ""))

    failures = read_csv(args.results[0] / "failures.csv")
    for d in args.results[1:]:
        failures += read_csv(d / "failures.csv")
    if failed or failures:
        sys.stdout.flush()
        print("\nWARNING: left out of the tables:", file=sys.stderr)
        for n, l, b in sorted(failed):
            print(f"  {b} at {n} x {l}: wrong result", file=sys.stderr)
        errors = {(f["config"], f["neurons"], f["layers"], f["detail"])
                  for f in failures if f["reason"] != "wrong result"}
        for config, n, l, detail in sorted(errors):
            print(f"  {config} at {n} x {l}: {detail}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
