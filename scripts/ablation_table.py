#!/usr/bin/env python3
"""Ablation tables from bench_matrix.py results of scripts/matrix/ablation.txt.

For each optimization X, prints the speedup X brings: baseline + X over its
baseline, best over best - X, and best + X over best. Two metrics, medians
over repetitions: kernel time (the layers, compact and dedup phases) and
end-to-end time. Then every configuration's kernel / end-to-end milliseconds.

The pairs come from the matrix file. A line ending in `# name` measures the
optimization `name`. Under a `# baseline + X` comment its baseline is the
preset it starts from, or --baseline if it has no --set flags (a preset that
turns X on by itself); under `# best - X` or `# best + X` it is compared with
that preset.

A configuration found in more than one results directory is taken from the
first one listed, so rerunning a reference configuration in a later job
doesn't change the earlier numbers.

Uses only the standard library so it runs on a bare cluster python3.

Usage: ablation_table.py RESULTS_DIR... [--matrix FILE] [--baseline NAME]
"""

import argparse
import csv
import shlex
import statistics
import sys
from collections import defaultdict
from pathlib import Path

KERNEL_PHASES = ("layers", "compact", "dedup")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def label(words):
    """sdnn_run's label for a configuration: preset+key=value+..."""
    return "+".join([words[0], *words[2::2]])


def pairs(matrix, baseline):
    """Yields (kind, name, without X, with X) for each named matrix line."""
    kind = None
    for raw in Path(matrix).read_text().splitlines():
        line, _, name = raw.partition("#")
        line, name = line.strip(), name.strip()
        if not line:
            for heading in ("baseline + X", "best - X", "best + X"):
                if name.startswith(heading):
                    kind = heading
            continue
        if not name or kind is None:
            continue
        words = shlex.split(line)
        if kind == "baseline + X":
            parent = words[0] if len(words) > 1 else baseline
            yield kind, name, parent, label(words)
        elif kind == "best - X":
            yield kind, name, label(words), words[0]
        else:
            yield kind, name, words[0], label(words)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("results", nargs="+", type=Path, help="bench_matrix.py output")
    parser.add_argument(
        "--matrix",
        default=Path(__file__).resolve().parent / "matrix" / "ablation.txt",
        help="matrix file naming the optimizations (default: ablation.txt)",
    )
    parser.add_argument(
        "--baseline", default="cuda", help="baseline for presets (default cuda)"
    )
    args = parser.parse_args()

    phases = defaultdict(list)  # (config, neurons, layers, phase) -> [ms]
    seconds = defaultdict(list)  # (config, neurons, layers) -> [s]
    failed = set()
    seen = set()  # (config, neurons, layers) taken from an earlier directory
    for d in args.results:
        here = set()
        for r in read_csv(d / "runs.csv"):
            key = (r["backend"], int(r["neurons"]), int(r["layers"]))
            if key in seen:
                continue
            here.add(key)
            seconds[key].append(float(r["seconds"]))
            if r["pass"] != "true":
                failed.add(key)
        for r in read_csv(d / "phases.csv"):
            key = (r["backend"], int(r["neurons"]), int(r["layers"]))
            if key in here:
                phases[(*key, r["phase"])].append(float(r["ms"]))
        seen |= here

    def kernel(config, n, l):
        parts = [phases.get((config, n, l, p)) for p in KERNEL_PHASES]
        if not parts[0]:
            return None
        return sum(statistics.median(p) for p in parts if p)

    def total(config, n, l):
        s = seconds.get((config, n, l))
        return statistics.median(s) * 1e3 if s else None

    rows = list(pairs(args.matrix, args.baseline))
    cells = sorted({(n, l) for _, n, l in seconds})
    head = " | ".join(f"{n}x{l}" for n, l in cells)
    for metric, value in (("kernel", kernel), ("end-to-end", total)):
        print(f"\n## Speedup from each optimization, {metric} time\n")
        print(f"| | X | {head} |")
        print("|---|---|" + "---:|" * len(cells))
        for kind, name, without, with_x in rows:
            cols = []
            for n, l in cells:
                a, b = value(without, n, l), value(with_x, n, l)
                cols.append(f"{a / b:.2f}x" if a and b else "-")
            print(f"| {kind} | {name} | " + " | ".join(cols) + " |")

    print("\n## Every configuration, kernel / end-to-end ms\n")
    print(f"| configuration | {head} |")
    print("|---|" + "---:|" * len(cells))
    for config in sorted({c for c, _, _ in seconds}):
        cols = []
        for n, l in cells:
            k, t = kernel(config, n, l), total(config, n, l)
            cols.append("-" if t is None else f"{k:,.1f} / {t:,.1f}")
        print(f"| `{config}` | " + " | ".join(cols) + " |")

    if failed:
        print("\nFAILED (pass=false):", file=sys.stderr)
        for key in sorted(failed):
            print(f"  {key}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
