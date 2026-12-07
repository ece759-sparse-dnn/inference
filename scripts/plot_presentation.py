"""Presentation figures, in the same style as plot_results.py.

- ladder: one bar per cumulative step (scripts/matrix/ladder.txt) at one
  size x depth, log scale. The wide bar is the end-to-end median, labeled
  with its speedup over the step before; the narrow bar inside a GPU step is
  its kernel time (layers + compact + dedup), so the gap between the two is
  setup (convert + upload).
- phases: where each GPU step's end-to-end time goes at one size x depth
  (convert, upload, kernels), as shares of its total: the bottleneck moving
  from the kernels to the host.
- coarsening: kernel-time speedup of K = 8 images per thread over K = 1 at
  each size, for one depth.
- scaling: edges/s against network size for `cuda`, the best configuration
  without dedup and `cuda_best`, one panel per depth, one line style per
  machine. Machines are never mixed in a line.

All read summary.csv and phases_summary.csv (from summarize_matrix.py) in the
directories given and skip what is missing, printing what they skipped, so
they run on partial data.

Usage, from python/, after scripts/chtc/collect.sh --apply (the ladder job
measured only the steps the scaling jobs didn't):
    c=../results/final/chtc
    p="uv run --group plots python ../scripts/plot_presentation.py"
    $p ladder $c/figures/ladder_1024x120.png $c/ladder/n* $c/scaling/n*
    $p ladder $c/figures/ladder_4096x1920.png $c/ladder/n* $c/scaling/n* \
        --neurons 4096 --layers 1920
    $p phases $c/figures/phases_4096x1920.png $c/ladder/n* $c/scaling/n* \
        --neurons 4096 --layers 1920
    $p coarsening $c/figures/coarsening.png $c/scaling/n* $c/scaling-baseline/n*
    $p scaling $c/figures/scaling.png --machine "CHTC, A100-SXM4-80GB" \
        $c/scaling/n* $c/scaling-baseline/n* $c/a100/n*
"""

import argparse
import sys
from pathlib import Path

from plot_results import (
    AQUA,
    BLUE,
    GRAY,
    INK,
    MUTED,
    ORANGE,
    kernel_ms,
    plt,
    read_csv,
)

V4 = (
    "cuda+cuda.images_per_thread=8+cuda.compact_after=8"
    "+cuda.compact_every=8+cuda.compact_on=gpu"
)
# (name on the slide, configuration labels that measure it). The first label
# found wins; later ones are equivalent configurations from older runs.
STEPS = [
    ("serial", ["serial"]),
    ("OpenMP", ["openmp"]),
    ("CUDA", ["cuda"]),
    ("+ coarsening\n(K = 8)", ["cuda+cuda.images_per_thread=8"]),
    ("+ compaction", [V4]),
    ("+ row dedup", ["cuda_coarse_dedup", "cuda_best+cuda.setup=host"]),
    ("+ GPU setup", ["cuda_best"]),
]
CPU_STEPS = {"serial", "OpenMP"}
LIGHT_BLUE = "#a9cdf4"  # BLUE's tint: the same GPU step, end to end
# (configuration label, legend name, color). The middle line is the best
# configuration the champions are compared with: dedup off, compaction every 8
# layers (results/final/chtc/a100/, scripts/matrix/a100.txt).
NO_DEDUP = "cuda_best+cuda.dedup_every=0+cuda.compact_after=8+cuda.compact_every=8"
SCALING_CONFIGS = [
    ("cuda", "cuda (baseline)", GRAY),
    (NO_DEDUP, "best without dedup", ORANGE),
    ("cuda_best", "cuda_best (with dedup)", BLUE),
]
MACHINE_STYLES = ["-", "--", ":"]


def load(dirs):
    """(label, neurons, layers) -> (summary row, {phase: median ms}); earlier
    dirs win."""
    out = {}
    for d in dirs:
        path = Path(d) / "summary.csv"
        if not path.exists():
            print(f"skipping {d}: no summary.csv", file=sys.stderr)
            continue
        phases = {}
        if (Path(d) / "phases_summary.csv").exists():
            for r in read_csv(Path(d) / "phases_summary.csv"):
                key = (r["backend"], int(r["neurons"]), int(r["layers"]))
                phases.setdefault(key, {})[r["phase"]] = float(r["median_ms"])
        for r in read_csv(path):
            key = (r["backend"], int(r["neurons"]), int(r["layers"]))
            out.setdefault(key, (r, phases.get(key, {})))
    return out


def steps_at(rows, neurons, layers, gpu_only=False):
    """[(slide name, summary row, phases)] for the steps measured here."""
    found = []
    for name, labels in STEPS:
        if gpu_only and name in CPU_STEPS:
            continue
        hits = [rows[k] for k in ((x, neurons, layers) for x in labels) if k in rows]
        if not hits:
            print(f"no data for {name!r} at {neurons}x{layers}", file=sys.stderr)
            continue
        found.append((name, *hits[0]))
    return found


def fmt_time(ms):
    if ms >= 1000:
        return f"{ms / 1e3:,.1f} s" if ms < 100e3 else f"{ms / 1e3:,.0f} s"
    return f"{ms:,.1f} ms" if ms < 100 else f"{ms:,.0f} ms"


def ladder(dirs, png, neurons, layers):
    steps = steps_at(load(dirs), neurons, layers)
    if not steps:
        sys.exit("ladder: nothing to plot")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    totals = [float(r["seconds"]) * 1e3 for _, r, _ in steps]
    prev = None
    for x, ((name, _, phases), total) in enumerate(zip(steps, totals)):
        cpu = name in CPU_STEPS
        ax.bar(x, total, width=0.66, color=GRAY if cpu else LIGHT_BLUE)
        kernels = kernel_ms(phases)
        if not cpu and kernels:
            ax.bar(x, kernels, width=0.3, color=BLUE)
            if total / kernels > 2.5:  # room for its own label
                ax.annotate(
                    fmt_time(kernels),
                    xy=(x + 0.15, kernels),
                    xytext=(3, -2),
                    textcoords="offset points",
                    ha="left",
                    va="top",
                    fontsize=8,
                    color=MUTED,
                )
        gain = f"\n{prev / total:,.1f}×" if prev else ""
        ax.annotate(
            fmt_time(total) + gain,
            xy=(x, total),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            color=INK,
        )
        prev = total
    ax.set_yscale("log")
    ax.set_ylim(
        min(min(totals), *(kernel_ms(p) or 1e9 for *_, p in steps)) / 3,
        max(totals) * 15,
    )
    ax.set_xticks(range(len(steps)), [n for n, *_ in steps])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("time (log scale)")
    first, last = steps[0][0], steps[-1][0].lstrip("+ ")
    ax.set_title(
        f"{neurons} neurons × {layers} layers: {totals[0] / totals[-1]:,.0f}× "
        f"from {first} to {last}",
        loc="left",
        fontsize=12,
    )
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GRAY, LIGHT_BLUE, BLUE)]
    labels = ["CPU, end to end", "GPU, end to end", "GPU kernels only"]
    if not any(n in CPU_STEPS for n, *_ in steps):
        handles, labels = handles[1:], labels[1:]
    ax.legend(handles, labels, loc="upper right", fontsize=9)
    fig.text(
        0.01,
        0.01,
        "medians on one A100; each bar adds one idea to the one before",
        color=MUTED,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(png, dpi=200)
    print(f"wrote {png}")


def phases(dirs, png, neurons, layers):
    steps = steps_at(load(dirs), neurons, layers, gpu_only=True)
    if not steps:
        sys.exit("phases: nothing to plot")
    parts = [
        ("kernels", BLUE, kernel_ms),
        ("convert (ELL)", ORANGE, lambda p: p.get("convert", 0.0)),
        ("upload", AQUA, lambda p: p.get("upload", 0.0)),
    ]

    fig, ax = plt.subplots(figsize=(10, 0.62 * len(steps) + 1.4))
    for y, (name, _, ph) in enumerate(steps):
        total = ph.get("total") or sum(f(ph) for *_, f in parts)
        left = 0.0
        for label, color, f in parts:
            share = f(ph) / total
            ax.barh(
                y,
                share,
                left=left,
                height=0.62,
                color=color,
                edgecolor="white",
                linewidth=2,
            )
            if share > 0.09:
                ax.text(
                    left + share / 2,
                    y,
                    f"{label}\n{share:.0%}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                )
            left += share
        ax.text(1.01, y, fmt_time(total), va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(steps)), [n.replace("\n", " ") for n, *_ in steps])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of end-to-end time")
    ax.set_title(
        f"{neurons} × {layers}: the bottleneck moves from the kernels to the host",
        loc="left",
        fontsize=12,
    )
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in parts]
    ax.legend(
        handles,
        [p[0] for p in parts],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=3,
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(png, dpi=200)
    print(f"wrote {png}")


def coarsening(dirs, png, layers):
    rows = load(dirs)
    sizes = sorted({n for (b, n, d) in rows if b == "cuda" and d == layers})
    pts = []
    for n in sizes:
        k8 = rows.get(("cuda+cuda.images_per_thread=8", n, layers))
        if k8 is None:
            print(f"coarsening: no K = 8 run at {n}", file=sys.stderr)
            continue
        pts.append((n, kernel_ms(rows[("cuda", n, layers)][1]) / kernel_ms(k8[1])))
    if not pts:
        sys.exit("coarsening: nothing to plot")

    fig, ax = plt.subplots(figsize=(6.4, 4))
    xs = range(len(pts))
    ax.bar(
        xs,
        [s for _, s in pts],
        width=0.6,
        color=[BLUE if s >= 1 else ORANGE for _, s in pts],
    )
    ax.axhline(1, color=INK, lw=1)
    for x, (_, s) in zip(xs, pts):
        ax.annotate(
            f"{s:.2f}×",
            xy=(x, s),
            xytext=(0, 4 if s >= 1 else -4),
            textcoords="offset points",
            ha="center",
            va="bottom" if s >= 1 else "top",
            fontsize=9,
            color=INK,
        )
    ax.set_xticks(list(xs), [str(n) for n, _ in pts])
    ax.set_ylim(0, max(s for _, s in pts) * 1.2)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("neurons")
    ax.set_ylabel("kernel speedup of K = 8 over K = 1")
    ax.set_title(
        f"Coarsening helps small layers only ({layers} layers)", loc="left", fontsize=12
    )
    fig.tight_layout()
    fig.savefig(png, dpi=200)
    print(f"wrote {png}")


def scaling(machines, png):
    loaded = [(label, load(dirs)) for label, dirs in machines]
    depths = sorted({k[2] for _, rows in loaded for k in rows})
    fig, axes = plt.subplots(
        1, len(depths), figsize=(4 * len(depths), 4.2), sharey=True, squeeze=False
    )
    for ax, layers in zip(axes[0], depths):
        for (machine, rows), style in zip(loaded, MACHINE_STYLES):
            for config, _, color in SCALING_CONFIGS:
                pts = sorted(
                    (n, float(r["edges_per_second"]))
                    for (b, n, d), (r, _) in rows.items()
                    if b == config and d == layers
                )
                if pts:
                    ax.plot(*zip(*pts), color=color, ls=style, lw=2, marker="o", ms=5)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        sizes = sorted({k[1] for _, rows in loaded for k in rows})
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.minorticks_off()
        ax.set_xlabel("neurons")
        ax.set_title(f"{layers} layers", loc="left", fontsize=11)
    axes[0][0].set_ylabel("edges/s, end to end (log scale)")
    handles = [
        plt.Line2D([], [], color=c, lw=2, marker="o", ms=5) for *_, c in SCALING_CONFIGS
    ]
    labels = [name for _, name, _ in SCALING_CONFIGS]
    if len(machines) > 1:
        handles += [
            plt.Line2D([], [], color=INK, ls=s, lw=2)
            for _, s in zip(machines, MACHINE_STYLES)
        ]
        labels += [m for m, _ in machines]
    else:
        fig.text(0.01, 0.01, machines[0][0], color=MUTED, fontsize=8.5)
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(png, dpi=200)
    print(f"wrote {png}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="figure", required=True)
    for name in ("ladder", "phases"):
        p = sub.add_parser(name)
        p.add_argument("png", type=Path)
        p.add_argument("dirs", nargs="+", type=Path)
        p.add_argument("--neurons", type=int, default=1024)
        p.add_argument("--layers", type=int, default=120)
    p = sub.add_parser("coarsening")
    p.add_argument("png", type=Path)
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--layers", type=int, default=1920)
    p = sub.add_parser("scaling")
    p.add_argument("png", type=Path)
    p.add_argument(
        "--machine",
        nargs="+",
        action="append",
        required=True,
        metavar=("LABEL", "DIR"),
        help="a machine's label, then its results directories (repeatable)",
    )
    args = parser.parse_args()
    args.png.parent.mkdir(parents=True, exist_ok=True)
    if args.figure == "ladder":
        ladder(args.dirs, args.png, args.neurons, args.layers)
    elif args.figure == "phases":
        phases(args.dirs, args.png, args.neurons, args.layers)
    elif args.figure == "coarsening":
        coarsening(args.dirs, args.png, args.layers)
    else:
        machines = [(m[0], [Path(d) for d in m[1:]]) for m in args.machine]
        if len(machines) > len(MACHINE_STYLES):
            sys.exit(f"at most {len(MACHINE_STYLES)} machines")
        scaling(machines, args.png)


if __name__ == "__main__":
    main()
