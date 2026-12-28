"""Charts for the README (docs/figures/*.png), from the JSON files the benchmark scripts write."""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zipnet.puzzle import ROOT  # noqa: E402

OUT = ROOT / "docs" / "figures"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
COL = {"fixed": "#b9c2cf", "warnsdorff": "#6b8fb8", "network": "#2a78d6"}
NAME = {"fixed": "Fixed order", "warnsdorff": "Warnsdorff", "network": "Network (ZipNet)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def grid(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def nodes_and_time(b):
    sizes = sorted(b["sizes"], key=int)
    x = np.array([int(s) for s in sizes])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (key, lab) in zip(axs, [("nodes", "Search nodes (median, log scale)"), ("ms", "Time per grid, inference included (median ms, log)")]):
        for o in ("fixed", "warnsdorff", "network"):
            med = [b["sizes"][s][o][f"{key}_median"] for s in sizes]
            p95 = [b["sizes"][s][o][f"{key}_p95"] for s in sizes]
            ax.plot(x, med, "-o", color=COL[o], lw=2.4, label=NAME[o])
            ax.fill_between(x, med, p95, color=COL[o], alpha=0.12, lw=0)
        ax.set_yscale("log")
        ax.set_xticks(x, [f"{s}×{s}" for s in x])
        ax.axvspan(4.5, 7.5, color="#e9f1fb", zorder=0)
        ax.text(6, ax.get_ylim()[0] * 1.4, "sizes seen in training", ha="center", color=MUTED, fontsize=9)
        ax.set_ylabel(lab)
        grid(ax)
    axs[0].legend(frameon=False, loc="lower right")
    axs[0].set_title("Work: nodes the DFS expands (band: median to p95)", loc="left", color=INK, fontsize=12)
    axs[1].set_title("Wall-clock time, one CPU thread", loc="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "benchmark.png")
    plt.close(fig)


def no_backtrack(b):
    sizes = sorted(b["sizes"], key=int)
    x = np.arange(len(sizes))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for j, o in enumerate(("fixed", "warnsdorff", "network")):
        v = [b["sizes"][s][o]["no_backtrack"] * 100 for s in sizes]
        ax.bar(x + (j - 1) * 0.27, v, width=0.26, color=COL[o], edgecolor=SURFACE, linewidth=1.5, label=NAME[o])
        for i, t in enumerate(v):
            ax.text(i + (j - 1) * 0.27, t + 1, f"{t:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x, [f"{s}×{s}" for s in sizes])
    ax.set_ylabel("Grids solved with zero backtracking (%)")
    ax.set_ylim(0, 105)
    grid(ax)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("First try: how often the very first branch is the solution", loc="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "no_backtrack.png")
    plt.close(fig)


def arena(a):
    from zipnet.arena import ALGOS
    sizes = sorted(a["sizes"], key=int)
    keys = [k for k in ALGOS if any(k in a["sizes"][s] for s in sizes)]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    colour = {"bfs": "#c9c7c0", "dijkstra": "#b0aea6", "bellman_ford": "#97958d", "astar_fifo": "#e8b27a",
              "astar_lifo": "#d9893d", "astar_random": "#f0cfa6", "astar_deadend_fifo": "#e07a7a",
              "astar_deadend_lifo": "#c44d4d", "dfs": "#b9a6d6", "dfs_prune": "#8c74b8", "dfs_warnsdorff": "#5e4a8c",
              "dfs_network": "#2a78d6"}
    for i, k in enumerate(keys):
        xs = [int(s) for s in sizes if k in a["sizes"][s] and a["sizes"][s][k]["solved"] > 0]
        ys = [a["sizes"][str(s)][k]["states_median"] if str(s) in a["sizes"] else a["sizes"][s][k]["states_median"]
              for s in xs]
        if not xs:
            continue
        style = "-" if k.startswith("dfs") else "--"
        lw = 3 if k == "dfs_network" else 1.8
        ax.plot(xs, ys, style, marker="o", lw=lw, color=colour.get(k, MUTED), label=ALGOS[k][0], zorder=3 if k == "dfs_network" else 2)
    ax.set_yscale("log")
    ax.set_xticks([int(s) for s in sizes], [f"{s}×{s}" for s in sizes])
    ax.set_ylabel("States explored (median over grids solved or not)")
    grid(ax)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
    ax.set_title("Arena: each line stops at the last size where the algorithm still solves a grid",
                 loc="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "arena.png")
    plt.close(fig)


def linkedin(b):
    """One square, phone-readable chart: median time on 10x10 for the three orders."""
    s = str(max(int(k) for k in b["sizes"]))
    vals = [b["sizes"][s][o]["nodes_median"] for o in ("fixed", "warnsdorff", "network")]
    fig, ax = plt.subplots(figsize=(6, 6))
    cols = [COL["fixed"], COL["warnsdorff"], COL["network"]]
    ax.bar(range(3), vals, width=0.62, color=cols, edgecolor=SURFACE, linewidth=2)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.03, f"{v:,.0f}", ha="center", va="bottom", fontsize=19, color=INK,
                fontweight="bold" if i == 2 else "normal")
    ax.set_xticks(range(3), ["Fixed order", "Classic heuristic\n(Warnsdorff)", "Neural network\n(ZipNet)"], fontsize=11)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(0, max(vals) * 1.2)
    fig.suptitle("Moves tried before finding the answer", x=0.028, ha="left", fontsize=17, color=INK, fontweight="bold")
    ax.set_title(f"Median search nodes, {s}×{s} grids never seen in training", loc="left", color=INK2, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "linkedin.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    bj = ROOT / "docs" / "results_benchmark.json"
    if bj.exists():
        b = json.loads(bj.read_text())
        nodes_and_time(b)
        no_backtrack(b)
        linkedin(b)
    aj = ROOT / "docs" / "results_arena.json"
    if aj.exists():
        arena(json.loads(aj.read_text()))
    print("figures in", OUT)
