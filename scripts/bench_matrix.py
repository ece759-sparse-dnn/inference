#!/usr/bin/env python3
"""Benchmark every configuration in one or more matrix files.

A matrix file lists sizes, depths and configurations, one per line:

    # comments and blank lines are ignored
    sizes 1024 4096          # applies to the configurations below it
    layers 120 480
    cuda
    cuda_compact8
    cuda --set cuda.compact_after=7 --set cuda.compact_every=8

A configuration is a backend or preset name, optionally followed by sdnn_run
--set flags. Each configuration runs at every size x depth in effect where it
appears. `sizes` and `layers` may appear again to change them for later lines.

Every run appends to OUT/runs.csv and OUT/phases.csv through sdnn_run's own
--csv and --phases flags. Configurations are shuffled within each round so
slow drift (thermals, other jobs) doesn't line up with one configuration.
Sizes without a converted dataset are skipped. A run that fails (exit status
not 0, e.g. out of memory or a wrong result) is recorded in OUT/failures.csv
and makes this script exit 1 at the end.

With --compare-to OTHER_SDNN_RUN (e.g. built from an older commit), every
configuration also runs with that binary, shuffled into the same order, and
its results go to OUT/compare/. Both builds then share the node, the GPU and
any drift, so `summarize_matrix.py OUT --compare OUT/compare` shows what the
code change alone did. Its failures go to OUT/compare/failures.csv but don't
change the exit status: an older build rejecting a newer option is expected.

Uses only the standard library so it runs on a bare cluster python3.

Usage: bench_matrix.py SDNN_RUN OUT MATRIX... [--warmup N] [--repeat N]
                       [--rounds N] [--seed N] [--sizes N...]
                       [--compare-to OTHER_SDNN_RUN] [--dry-run]
"""

import argparse
import csv
import datetime
import itertools
import os
import random
import shlex
import socket
import subprocess
import sys
from pathlib import Path


def parse_matrix(path):
    """Yields (config_args, size, layers) for every entry in a matrix file."""
    sizes, depths = [1024], [120]
    for number, raw in enumerate(Path(path).read_text().splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        words = shlex.split(line)
        where = f"{path}:{number}"
        if words[0] in ("sizes", "layers"):
            try:
                values = [int(w) for w in words[1:]]
            except ValueError:
                sys.exit(f"{where}: '{words[0]}' expects integers")
            if not values:
                sys.exit(f"{where}: '{words[0]}' needs at least one value")
            if words[0] == "sizes":
                sizes = values
            else:
                depths = values
            continue
        if words[0].startswith("-"):
            sys.exit(f"{where}: a configuration starts with a backend name")
        for flag in words[1::2]:
            if flag != "--set":
                sys.exit(f"{where}: only --set flags are allowed, got '{flag}'")
        for size, layers in itertools.product(sizes, depths):
            yield tuple(words), size, layers


def data_dir():
    env = os.environ.get("SDNN_DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parent.parent / "data"


def describe_node(binary, args):
    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    root = Path(__file__).resolve().parent.parent
    # CHTC jobs run a `git archive` export with no .git; SDNN_COMMIT names it.
    changes = run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"])
    dirty = "unknown" if changes == "unknown" else ("yes" if changes else "no")
    lines = [
        f"date:    {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"host:    {socket.gethostname()}",
        f"commit:  {os.environ.get('SDNN_COMMIT') or run(['git', '-C', str(root), 'rev-parse', '--short', 'HEAD'])}",
        f"dirty:   {dirty}",
        f"gpu:     {run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'])}",
        f"binary:  {binary}",
        *([f"compare: {args.compare_to} "
           f"(commit {os.environ.get('COMPARE_COMMIT') or 'unknown'})"]
          if args.compare_to else []),
        f"data:    {data_dir()}",
        f"command: {shlex.join(sys.argv)}",
        f"warmup:  {args.warmup}   repeat: {args.repeat}   rounds: {args.rounds}   seed: {args.seed}",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary", help="path to sdnn_run")
    parser.add_argument("out", type=Path, help="results directory (created)")
    parser.add_argument("matrix", nargs="+", help="matrix files")
    parser.add_argument("--warmup", type=int, default=1,
                        help="untimed runs per sdnn_run call (default 1)")
    parser.add_argument("--repeat", type=int, default=5,
                        help="timed runs per sdnn_run call (default 5)")
    parser.add_argument("--rounds", type=int, default=1,
                        help="passes over the whole matrix (default 1)")
    parser.add_argument("--seed", type=int, default=759,
                        help="shuffle seed (default 759)")
    parser.add_argument("--sizes", type=int, nargs="+",
                        help="only run these sizes (e.g. the ones this node can hold)")
    parser.add_argument("--compare-to", metavar="OTHER_SDNN_RUN",
                        help="also run every configuration with this sdnn_run, "
                             "interleaved; results in OUT/compare/")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the commands without running them")
    args = parser.parse_args()

    entries = list(dict.fromkeys(e for m in args.matrix for e in parse_matrix(m)))
    if args.sizes:
        entries = [e for e in entries if e[1] in args.sizes]

    missing = sorted({size for _, size, _ in entries
                      if not (data_dir() / "bin" / f"neuron{size}" / ".done").exists()})
    if missing:
        print(f"skipping sizes without a converted dataset in {data_dir()}: "
              f"{' '.join(map(str, missing))}", file=sys.stderr)
        entries = [e for e in entries if e[1] not in missing]
    if not entries:
        sys.exit("nothing to run")

    # (name, sdnn_run, results directory) per build
    builds = [("", args.binary, args.out)]
    if args.compare_to:
        builds.append(("compare", args.compare_to, args.out / "compare"))

    if not args.dry_run:
        for _, _, out in builds:
            out.mkdir(parents=True, exist_ok=True)
        (args.out / "node.txt").write_text(describe_node(args.binary, args))
        for matrix in args.matrix:
            (args.out / Path(matrix).name).write_text(Path(matrix).read_text())

    # CUDA runs don't use OpenMP threads, but sdnn_run records the count; pin
    # it so labels match across nodes.
    env = {**os.environ}
    env.setdefault("OMP_NUM_THREADS", "1")

    rng = random.Random(args.seed)
    failures = {out: [] for _, _, out in builds}
    runs = [(build, *entry) for build in builds for entry in entries]
    total = len(runs) * args.rounds
    done = 0
    for round_ in range(1, args.rounds + 1):
        order = runs[:]
        rng.shuffle(order)
        for (name, binary, out), config, size, layers in order:
            done += 1
            cmd = [binary, "--backend", config[0], *config[1:],
                   "--size", str(size), "--layers", str(layers),
                   "--warmup", str(args.warmup), "--repeat", str(args.repeat),
                   "--csv", str(out / "runs.csv"),
                   "--phases", str(out / "phases.csv")]
            tag = f" [{name}]" if name else ""
            print(f"[{done}/{total}] round {round_}{tag}: {shlex.join(cmd)}",
                  flush=True)
            if args.dry_run:
                continue
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if result.returncode == 0:
                print(result.stdout.strip().splitlines()[-1], flush=True)
                continue
            # Exit 1 with a CSV row means a wrong result; without one, the run
            # didn't finish (out of memory, bad option, crash).
            rows = list(csv.DictReader(result.stdout.splitlines()))
            reason = "wrong result" if rows and rows[-1].get("pass") == "false" else "error"
            lines = result.stderr.strip().splitlines()
            errors = [line for line in lines if line.startswith("error:")]
            detail = (errors or lines or [""])[-1]
            print(f"  FAILED ({reason}): {detail}", file=sys.stderr, flush=True)
            failures[out].append({"round": round_, "config": shlex.join(config),
                             "neurons": size, "layers": layers,
                             "status": result.returncode, "reason": reason,
                             "detail": detail})

    for out, rows in failures.items():
        if not rows:
            continue
        with open(out / "failures.csv", "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            if f.tell() == 0:
                writer.writeheader()
            writer.writerows(rows)
        print(f"\n{len(rows)} run(s) failed; see {out / 'failures.csv'}",
              file=sys.stderr)
    if failures[args.out]:
        return 1
    if not args.dry_run:
        print(f"\nresults: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
