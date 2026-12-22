"""Draw the vorticity (local spin) of a result file.

    python src/plot.py results/cuda_naive.bin results/vorticity_cuda.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    source, target = sys.argv[1:3]
    nx, ny = np.fromfile(source, dtype=np.int32, count=2)
    _, ux, uy = np.fromfile(source, dtype=np.float32, offset=8).reshape(3, ny, nx)
    solid = (ux == 0) & (uy == 0)
    spin = np.gradient(uy, axis=1) - np.gradient(ux, axis=0)
    spin = np.ma.array(spin * ny / 100, mask=solid)   # same colours on any grid size

    spin = spin[:, 3:-3]       # the inlet and outlet edges are not real flow

    colours = plt.get_cmap("RdBu_r").copy()
    colours.set_bad("black")
    fig, ax = plt.subplots(figsize=(10, 10 * ny / nx + 0.3))
    ax.imshow(spin, origin="lower", cmap=colours, vmin=-0.02, vmax=0.02)
    ax.set_title(f"Vorticity behind a cylinder, {nx} x {ny} cells")
    ax.axis("off")
    fig.savefig(target, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
