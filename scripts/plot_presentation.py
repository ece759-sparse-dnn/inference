"""Presentation figures, in the same style as plot_results.py.

- ladder: one bar per cumulative step (scripts/matrix/ladder.txt) at one
  size x depth, end-to-end median, log scale, with each step's speedup over
  the step before it.
- scaling: edges/s against network size for `cuda` and `cuda_best`, one panel
  per depth, one line style per machine. Machines are never mixed in a line.

Both read summary.csv (from summarize_matrix.py) in the directories given and
skip what is missing, printing what they skipped, so they run on partial data.

Usage, from python/ (CHTC jobs unpacked as results/final/chtc/<job>/results/):
    c=../results/final/chtc
    uv run --group plots python ../scripts/plot_presentation.py ladder \
        $c/figures/ladder.png $c/*/results/matrix
    uv run --group plots python ../scripts/plot_presentation.py ladder \
        $c/figures/ladder_4096x1920.png $c/*/results/matrix --neurons 4096 --layers 1920
    uv run --group plots python ../scripts/plot_presentation.py scaling \
        $c/figures/scaling.png --machine "CHTC, A100-SXM4-80GB" $c/*/results/matrix
"""

import argparse
import sys
from pathlib import Path

from plot_results import AQUA, BLUE, GRAY, INK, MUTED, ORANGE, plt, read_csv

# (name on the slide, configuration labels that measure it, color). The first
# label found wins; later ones are equivalent configurations from older runs.
STEPS = [
    ("serial", ["serial"], GRAY),
    ("OpenMP", ["openmp"], GRAY),
    ("CUDA", ["cuda"], BLUE),
    ("+ coarsening\n(K = 8)", ["cuda+cuda.images_per_thread=8"], BLUE),
    (
        "+ compaction",
        [
            (
                "cuda+cuda.images_per_thread=8+cuda.compact_after=8"
                "+cuda.compact_every=8+cuda.compact_on=gpu"
            )
        ],
        AQUA,
    ),
    ("+ row dedup", ["cuda_coarse_dedup", "cuda_best+cuda.setup=host"], AQUA),
    ("+ GPU setup", ["cuda_best"], ORANGE),
]
SCALING_CONFIGS = [("cuda", GRAY), ("cuda_best", BLUE)]
MACHINE_STYLES = ["-", "--", ":"]


def summaries(dirs):
    """(label, neurons, layers) -> row of summary.csv; earlier dirs win."""
    out = {}
    for d in dirs:
        path = Path(d) / "summary.csv"
        if not path.exists():
            print(f"skipping {d}: no summary.csv", file=sys.stderr)
            continue
        for r in read_csv(path):
            key = (r["backend"], int(r["neurons"]), int(r["layers"]))
            out.setdefault(key, r)
    return out


def ladder(dirs, png, neurons, layers):
    rows = summaries(dirs)
    names, seconds, colors = [], [], []
    for name, labels, color in STEPS:
        found = [rows[k] for k in ((x, neurons, layers) for x in labels) if k in rows]
        if not found:
            print(f"ladder: no data for {name!r}", file=sys.stderr)
            continue
        names.append(name)
        seconds.append(float(found[0]["seconds"]))
        colors.append(color)
    if not names:
        sys.exit("ladder: nothing to plot")

    fig, ax = plt.subplots(figsize=(10, 4.6))
    xs = range(len(names))
    ax.bar(xs, seconds, color=colors, width=0.62)
    ax.set_yscale("log")
    ax.set_ylim(min(seconds) / 3, max(seconds) * 12)
    for x, s, prev in zip(xs, seconds, [None, *seconds[:-1]]):
        time = f"{s:,.1f} s" if s >= 1 else f"{s * 1e3:,.1f} ms"
        gain = f"\n{prev / s:,.1f}×" if prev else ""
        ax.annotate(
            time + gain,
            xy=(x, s),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            color=INK,
        )
    ax.set_xticks(list(xs), names)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("end-to-end time (log scale)")
    total = seconds[0] / seconds[-1]
    ax.set_title(
        f"{neurons} neurons × {layers} layers: {total:,.0f}× from "
        f"{names[0].splitlines()[0]} to {names[-1].splitlines()[0].lstrip('+ ')}",
        loc="left",
        fontsize=12,
    )
    fig.text(0.01, 0.01, "medians; each bar adds one idea", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(png, dpi=200)
    print(f"wrote {png}")


def scaling(machines, png):
    loaded = [(label, summaries(dirs)) for label, dirs in machines]
    depths = sorted({k[2] for _, rows in loaded for k in rows})
    fig, axes = plt.subplots(
        1, len(depths), figsize=(4 * len(depths), 4.2), sharey=True, squeeze=False
    )
    for ax, layers in zip(axes[0], depths):
        for (machine, rows), style in zip(loaded, MACHINE_STYLES):
            for config, color in SCALING_CONFIGS:
                pts = sorted(
                    (n, float(r["edges_per_second"]))
                    for (b, n, d), r in rows.items()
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
    axes[0][0].set_ylabel("edges/s (log scale)")
    handles = [
        plt.Line2D([], [], color=c, lw=2, marker="o", ms=5) for _, c in SCALING_CONFIGS
    ] + [
        plt.Line2D([], [], color=INK, ls=s, lw=2)
        for _, s in zip(machines, MACHINE_STYLES)
    ]
    labels = [c for c, _ in SCALING_CONFIGS] + [m for m, _ in machines]
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(png, dpi=200)
    print(f"wrote {png}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="figure", required=True)
    p = sub.add_parser("ladder")
    p.add_argument("png", type=Path)
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--neurons", type=int, default=1024)
    p.add_argument("--layers", type=int, default=120)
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
    else:
        machines = [(m[0], [Path(d) for d in m[1:]]) for m in args.machine]
        if len(machines) > len(MACHINE_STYLES):
            sys.exit(f"at most {len(MACHINE_STYLES)} machines")
        scaling(machines, args.png)


if __name__ == "__main__":
    main()
