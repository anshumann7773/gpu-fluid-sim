"""Draws results/benchmark.png from results/benchmark.json (largest grid)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
INK, GREY, BLUE = "#191919", "#666666", "#257de0"
NAMES = {
    "cpu": "C++ on the CPU",
    "cuda_naive": "CUDA naive",
    "cuda_fused_aos": "CUDA fused, AoS layout",
    "cuda_fused": "CUDA fused, SoA layout",
    "cuda_twostep": "CUDA two-step",
}


def main():
    data = json.loads((ROOT / "results/benchmark.json").read_text())
    grid = list(data["mlups"]["cuda_naive"])[-1]
    speeds = [data["mlups"][version][grid] for version in NAMES]
    limit = data["one_step_limit_mlups"]

    fig, ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
    bars = ax.barh(list(NAMES.values()), speeds, height=0.5, color=BLUE)
    for bar, speed in zip(bars, speeds):       # inside the bar if there is room
        fits = speed > 0.1 * max(speeds)
        ax.annotate(f"{speed:,.0f}", (speed, bar.get_y() + bar.get_height() / 2),
                    xytext=(-6 if fits else 6, 0), textcoords="offset points", va="center",
                    ha="right" if fits else "left", color="white" if fits else INK, fontsize=10)
    ax.axvline(limit, color=GREY, linewidth=1.5, linestyle=(0, (4, 2.7)))
    ax.annotate(f"memory limit for one step at a time: {limit:,.0f}", (limit, 1.0),
                xycoords=("data", "axes fraction"), xytext=(0, 4), textcoords="offset points",
                ha="right" if limit > max(speeds) / 2 else "left", color=GREY, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.03 * max(*speeds, limit))
    threads = data["cpu"].rsplit(", ", 1)[1]
    ax.set_xlabel(f"million cell updates per second (MLUPS), {grid.replace('x', ' × ')} grid, "
                  f"{data['gpu']}, CPU with {threads}", color=GREY)
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.tick_params(length=0, colors=GREY)
    ax.tick_params(axis="y", colors=INK, labelsize=10)
    fig.savefig(ROOT / "results/benchmark.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
