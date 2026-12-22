"""Draws results/flow.gif: one full period of the vortex street, as an endless loop.

    python tools/make_animation.py        # about 2 minutes
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import lbm_cpu as lbm  # noqa: E402

NX, NY, U_IN, SETTLE = 400, 100, 0.1, 24000
PERIOD, FRAMES = 1026, 38        # the wake repeats every 1026 steps (check_physics.py)


def vorticity(f, solid):
    _, ux, uy = lbm.moments(f)
    ux, uy = np.where(solid, 0, ux), np.where(solid, 0, uy)
    spin = np.gradient(uy, axis=1) - np.gradient(ux, axis=0)
    return np.ma.array(spin, mask=solid)[:, 3:-3]   # without the inlet and outlet edges


def main():
    solid = lbm.cylinder(NX, NY)
    omega = lbm.omega_for(NY, 100, U_IN)
    f = lbm.initial_state(NX, NY, U_IN, np.float32)
    for _ in range(SETTLE):
        f = lbm.step(f, omega, solid, U_IN)
    frames = []
    for _ in range(FRAMES):
        frames.append(vorticity(f, solid))
        for _ in range(PERIOD // FRAMES):
            f = lbm.step(f, omega, solid, U_IN)

    colours = plt.get_cmap("RdBu_r").copy()
    colours.set_bad("black")
    fig = plt.figure(figsize=(8, 2), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    image = ax.imshow(frames[0], origin="lower", cmap=colours, vmin=-0.02, vmax=0.02,
                      interpolation="bilinear", aspect="auto")
    animation = FuncAnimation(fig, lambda k: [image.set_data(frames[k])], frames=FRAMES)
    animation.save(ROOT / "results/flow.gif", writer=PillowWriter(fps=19))


if __name__ == "__main__":
    main()
