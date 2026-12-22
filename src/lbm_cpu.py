"""CPU reference solver: 2D Lattice Boltzmann (D2Q9, BGK) in NumPy.

This is the slow, easy-to-read version. Every other version (C++, CUDA) does
exactly the same steps a-f, so their results can be compared cell by cell.

    python src/lbm_cpu.py --steps 24000
"""
import argparse
import time
from pathlib import Path

import numpy as np

# The 9 directions a particle packet can move in, their weights, and for each
# direction the index of the opposite one (used for bounce-back at walls).
#              0    1    2    3    4    5    6    7    8
CX = np.array([0,   1,   0,  -1,   0,   1,  -1,  -1,   1])
CY = np.array([0,   0,   1,   0,  -1,   1,   1,  -1,  -1])
W = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
OPP = np.array([0,  3,   4,   1,   2,   7,   8,   5,   6])


def equilibrium(rho, ux, uy, dtype):
    """The balanced state a cell relaxes towards, given density and velocity."""
    feq = np.empty((9,) + rho.shape, dtype=dtype)
    usq = 1.5 * (ux * ux + uy * uy)
    for i in range(9):
        cu = 3.0 * (CX[i] * ux + CY[i] * uy)
        feq[i] = dtype(W[i]) * rho * (1.0 + cu + 0.5 * cu * cu - usq)
    return feq


def moments(f):
    """Density and velocity of every cell, from its 9 numbers."""
    rho = f.sum(axis=0)
    ux = (f[1] + f[5] + f[8] - f[3] - f[6] - f[7]) / rho
    uy = (f[2] + f[5] + f[6] - f[4] - f[7] - f[8]) / rho
    return rho, ux, uy


def cylinder(nx, ny):
    """Solid cells: a circle of radius ny/10, one fifth of the way in."""
    y, x = np.mgrid[0:ny, 0:nx]
    r = ny // 10
    return (x - nx // 5) ** 2 + (y - ny // 2) ** 2 <= r * r


def omega_for(ny, re, u_in):
    """Relaxation rate that gives the requested Reynolds number."""
    diameter = 2 * (ny // 10)
    nu = u_in * diameter / re          # viscosity in lattice units
    tau = 3.0 * nu + 0.5
    return 1.0 / tau


def initial_state(nx, ny, u_in, dtype):
    """Uniform flow, plus a tiny sideways wiggle.

    Without the wiggle the flow is perfectly symmetric and the vortices would
    only start once rounding errors had grown large enough.
    """
    y = np.arange(ny, dtype=dtype)[:, None]
    ux = np.full((ny, nx), u_in, dtype=dtype)
    uy = np.zeros((ny, nx), dtype=dtype) + dtype(0.01 * u_in) * np.sin(
        dtype(2 * np.pi / ny) * y)
    return equilibrium(np.ones((ny, nx), dtype=dtype), ux, uy, dtype)


def step(f, omega, solid=None, u_in=None):
    """Advance one time step.

    solid=None means no obstacle; u_in=None means periodic left/right edges
    (both are used by the physics tests).
    """
    dtype = f.dtype.type
    # a) density and velocity
    rho, ux, uy = moments(f)
    # b) equilibrium
    feq = equilibrium(rho, ux, uy, dtype)
    # c) collision: move part of the way towards equilibrium
    post = f + dtype(omega) * (feq - f)
    # d) bounce-back: inside the cylinder, packets turn around
    if solid is not None:
        post[:, solid] = f[OPP][:, solid]
    # e) inlet: fresh fluid at u_in. outlet: copy the neighbouring column
    if u_in is not None:
        one = np.ones(1, dtype=dtype)
        post[:, :, 0] = equilibrium(one, dtype(u_in) * one, 0 * one, dtype)
        post[:, :, -1] = post[:, :, -2]
    # f) streaming: every packet moves one cell in its direction
    for i in range(9):
        post[i] = np.roll(post[i], (CY[i], CX[i]), axis=(0, 1))
    return post


def save_fields(path, f, solid):
    """Binary file shared by all versions: nx, ny, then rho, ux, uy (float32)."""
    rho, ux, uy = moments(f)
    ux, uy = np.where(solid, 0, ux), np.where(solid, 0, uy)
    ny, nx = rho.shape
    with open(path, "wb") as out:
        np.array([nx, ny], dtype=np.int32).tofile(out)
        np.stack([rho, ux, uy]).astype(np.float32).tofile(out)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--nx", type=int, default=400)
    p.add_argument("--ny", type=int, default=100)
    p.add_argument("--steps", type=int, default=24000)
    p.add_argument("--re", type=float, default=100.0)
    p.add_argument("--u", type=float, default=0.1, help="inlet speed (keep <= 0.1)")
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--out", default="results/numpy.bin")
    a = p.parse_args()

    solid = cylinder(a.nx, a.ny)
    omega = omega_for(a.ny, a.re, a.u)
    f = initial_state(a.nx, a.ny, a.u, getattr(np, a.dtype))

    start = time.perf_counter()
    for _ in range(a.steps):
        f = step(f, omega, solid, a.u)
    seconds = time.perf_counter() - start

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_fields(a.out, f, solid)
    mlups = a.nx * a.ny * a.steps / seconds / 1e6
    print(f"version=numpy nx={a.nx} ny={a.ny} steps={a.steps} "
          f"seconds={seconds:.4f} mlups={mlups:.1f}")


if __name__ == "__main__":
    main()
