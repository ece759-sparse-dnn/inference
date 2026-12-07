"""Figures for results/final/euler, written to results/final/euler/figures/.

- kernel_vs_depth.png: kernel time of `cuda` and `cuda_best` against depth,
  next to the times CoSpDNN and SNICIT report.
- phases_best.png: where `cuda_best`'s end-to-end time goes.
- rows_per_layer.png: active images and distinct rows after each layer
  (results/final/euler/rows/, from scripts/row_profile.py).
- layer_time.png: GPU time of each layer of `cuda_best` at 1920 layers
  (results/final/euler/profile/, from scripts/nsys_layers.py and
  scripts/gather_spread.py).
- omp_scaling.png: OpenMP speedup over one thread for each loop schedule
  (results/final/euler/openmp/, from scripts/schedule_sweep.sh).

Kernel time is the layers + compact + dedup phases from summarize_matrix.py's
phases_summary.csv in the n*/ directories only: the main ablation run.
tiled/ (the tiled kernel, which cuda_best leaves out) isn't plotted.

Usage, from python/:
    uv run --group plots python ../scripts/plot_results.py ../results/final/euler
"""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reported single-GPU times (ms). CoSpDNN (HPEC 2025 champion, A800): from the
# throughput in its Table I. SNICIT (ICPP 2023, RTX A6000): its Table 3.
REPORTED = {
    "CoSpDNN (A800, reported)": {
        (1024, 120): 3.43, (1024, 480): 10.46, (1024, 1920): 37.45,
        (4096, 120): 10.61, (4096, 480): 28.84, (4096, 1920): 101.90,
    },
    "SNICIT (A6000, reported)": {
        (1024, 120): 13.40, (1024, 480): 25.10, (1024, 1920): 72.52,
        (4096, 120): 32.39, (4096, 480): 44.17, (4096, 1920): 89.30,
    },
}  # fmt: skip

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
)
INK, MUTED, GRID, GRAY = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#9c9c9c"
KERNEL_PHASES = ("layers", "compact", "dedup")
SIZES = (1024, 4096)
DEPTHS = (120, 480, 1920)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def phase_medians(root):
    """(backend, neurons, layers) -> {phase: median ms}"""
    out = defaultdict(dict)
    for path in sorted(root.glob("n*/phases_summary.csv")):
        for r in read_csv(path):
            key = (r["backend"], int(r["neurons"]), int(r["layers"]))
            out[key][r["phase"]] = float(r["median_ms"])
    return out


def kernel_ms(phases):
    return sum(phases.get(p, 0.0) for p in KERNEL_PHASES)


def kernel_vs_depth(medians, out):
    series = [
        ("cuda (ours)", GRAY, "-", lambda n, d: kernel_ms(medians[("cuda", n, d)])),
        (
            "cuda_best (ours)",
            BLUE,
            "-",
            lambda n, d: kernel_ms(medians[("cuda_best", n, d)]),
        ),
        *[
            (name, color, "--", lambda n, d, t=times: t[(n, d)])
            for (name, times), color in zip(REPORTED.items(), (ORANGE, AQUA))
        ],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, n in zip(axes, SIZES):
        ends = []
        for name, color, style, value in series:
            ys = [value(n, d) for d in DEPTHS]
            ax.plot(DEPTHS, ys, color=color, ls=style, lw=2, marker="o", ms=5)
            ends.append((ys[-1], name.split(" ")[0]))
        # End labels, spread apart (in log space) where values are close
        placed = []
        for y, _ in sorted(ends):
            p = math.log10(y)
            placed.append(max(p, placed[-1] + 0.3) if placed else p)
        for (y, short), p in zip(sorted(ends), placed):
            ax.annotate(
                f"{short} {y:,.0f} ms" if y >= 100 else f"{short} {y:.1f} ms",
                xy=(DEPTHS[-1], y),
                xytext=(DEPTHS[-1] * 1.12, 10**p),
                va="center",
                fontsize=8.5,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(DEPTHS, [str(d) for d in DEPTHS])
        ax.minorticks_off()
        ax.set_xlim(100, 9000)
        ax.set_xlabel("layers")
        ax.set_title(f"{n} neurons", loc="left", fontsize=11)
    axes[0].set_ylabel("kernel time, ms (log scale)")
    handles = [
        plt.Line2D([], [], color=c, ls=s, lw=2, marker="o", ms=5)
        for _, c, s, _ in series
    ]
    fig.legend(
        handles,
        [name for name, *_ in series],
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.93),
        fontsize=9,
    )
    fig.suptitle(
        "Kernel time against depth (ours: RTX 4000 Ada, medians)",
        x=0.01,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "kernel_vs_depth.png", dpi=200)


def phases_best(medians, out):
    order = ["upload", "convert", "layers", "compact", "dedup", "result"]
    colors = dict(zip(order, (BLUE, ORANGE, AQUA, GRAY, YELLOW, MAGENTA)))
    cells = [(n, d) for n in SIZES for d in DEPTHS]
    present = [
        p for p in order if any(medians[("cuda_best", *c)].get(p) for c in cells)
    ]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels = [f"{n} x {d}" for n, d in cells]
    left = [0.0] * len(cells)
    for p in present:
        widths = [medians[("cuda_best", *c)].get(p, 0.0) for c in cells]
        ax.barh(
            labels,
            widths,
            left=left,
            color=colors[p],
            edgecolor="white",
            linewidth=1,
            label=p,
        )
        left = [a + b for a, b in zip(left, widths)]
    for y, total in enumerate(left):
        ax.annotate(
            f"{total:,.0f} ms",
            xy=(total, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
    ax.invert_yaxis()
    ax.set_xlabel("median ms per phase, stacked (end-to-end also has host overhead)")
    ax.set_xlim(0, max(left) * 1.12)
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=len(present), loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    fig.suptitle("Where cuda_best's time goes", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "phases_best.png", dpi=200)


def rows_per_layer(rows_dir, out, shown=40):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, n in zip(axes, SIZES):
        rows = read_csv(rows_dir / f"rows_{n}.csv")
        layer = [int(r["layer"]) for r in rows]
        active = [int(r["active_images"]) for r in rows]
        distinct = [int(r["distinct_rows"]) for r in rows]
        ax.plot(layer[: shown + 1], active[: shown + 1], color=BLUE, lw=2,
                label="active images")  # fmt: skip
        ax.plot(layer[: shown + 1], distinct[: shown + 1], color=ORANGE, lw=2,
                ls="--", label="distinct rows")  # fmt: skip
        one = next(l for l, d in zip(layer, distinct) if d == 1)
        ax.axvline(one, color=MUTED, lw=1, ls=":")
        ax.annotate(
            f"1 distinct row\nfrom layer {one}",
            xy=(one, 1),
            xytext=(one + 1.5, 6),
            fontsize=9,
        )
        ax.annotate(
            f"{active[-1]:,} images, 1 row\nthrough layer {layer[-1]:,}",
            xy=(shown, active[shown]),
            xytext=(shown - 15, active[shown] * 3.5),
            fontsize=9,
        )
        ax.set_yscale("log")
        ax.set_ylim(0.7, 1.2e5)
        ax.set_xlim(0, shown)
        ax.set_xlabel("layer")
        ax.set_title(f"{n} neurons", loc="left", fontsize=11)
    axes[0].set_ylabel("count (log scale)")
    axes[0].legend(loc="lower left")
    fig.suptitle(
        "Surviving images and distinct rows after each layer (60,000 images)",
        x=0.01,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out / "rows_per_layer.png", dpi=200)


def layer_time(profile_dir, out, early=15):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    walls = {}
    for n, color in zip(SIZES, (BLUE, ORANGE)):
        rows = read_csv(profile_dir / f"layers_{n}x1920.csv")
        layer = [int(r["layer"]) for r in rows]
        wall = [float(r["wall_us"]) for r in rows]
        walls[n] = wall
        share = sum(wall[:early]) / sum(wall)
        ax.plot(layer, wall, color=color, lw=1.5,
                label=f"{n} neurons: {sum(wall) / 1e3:.1f} ms in all, "
                f"{share:.0%} in layers 1-{early}")  # fmt: skip
    ax.axvline(early, color=MUTED, lw=1, ls=":")
    # Mark the first layer whose gathers are much more scattered than the
    # previous layer's (scripts/gather_spread.py)
    n = SIZES[-1]
    spread = [
        float(r["lines_per_warp"])
        for r in read_csv(profile_dir / f"gather_spread_{n}.csv")
    ]
    jump = next(
        (i for i in range(1, len(spread)) if spread[i] > 4 * spread[i - 1]), None
    )
    if jump is not None:
        ax.annotate(
            f"{n}, layer {jump + 1}: each warp's gathers span\n"
            f"~{spread[jump]:.0f} cache lines instead of {spread[jump - 1]:.0f}",
            xy=(jump + 1, walls[n][jump]),
            xytext=(1.2, 12),
            fontsize=8.5,
            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8},
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 1920)
    ax.set_xlabel("layer (log scale)")
    ax.set_ylabel("GPU time per layer, us (log scale)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(
        "cuda_best, 1920 layers: GPU time per layer, dedup included (nsys)",
        loc="left",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out / "layer_time.png", dpi=200)


def omp_scaling(openmp_dir, out, cores=24):
    times = defaultdict(list)
    for r in read_csv(openmp_dir / "sweep.csv"):
        if r["backend"] == "openmp":
            times[(r["schedule"], int(r["threads"]))].append(float(r["seconds"]))
    medians = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
    threads = sorted({t for _, t in medians})
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot([1, cores], [1, cores], color=GRAY, lw=1, ls=":", label="linear")
    ax.axvspan(cores, threads[-1] + 2, color=GRID, alpha=0.6, lw=0)
    ax.text(cores + 1, 2, "more threads than cores", fontsize=9, color=MUTED)
    for schedule, color in (
        ("dynamic,1", BLUE),
        ("dynamic,64", AQUA),
        ("guided", YELLOW),
        ("static", ORANGE),
    ):
        one = medians[(schedule, 1)]
        speedup = [one / medians[(schedule, t)] for t in threads]
        ax.plot(threads, speedup, color=color, lw=2, marker="o", ms=5, label=schedule)
    ax.set_xlim(0, threads[-1] + 2)
    ax.set_ylim(0, cores + 1)
    ax.set_xticks(threads)
    ax.set_xlabel("OpenMP threads")
    ax.set_ylabel("speedup over 1 thread")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(
        "OpenMP strong scaling at 1024 x 120, 24 cores (Euler, medians)",
        loc="left",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out / "omp_scaling.png", dpi=200)


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/final/euler")
    out = root / "figures"
    out.mkdir(exist_ok=True)
    medians = phase_medians(root)
    kernel_vs_depth(medians, out)
    phases_best(medians, out)
    rows_per_layer(root / "rows", out)
    layer_time(root / "profile", out)
    omp_scaling(root / "openmp", out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
