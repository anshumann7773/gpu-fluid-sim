"""Check the NumPy solver against known physics. Needs no GPU.

1. Viscosity: a sine-shaped flow must die out at the rate exp(-nu k^2 t).
   This has an exact solution, so it tests collision and streaming strictly.
2. Vortex shedding: the wake must swing at a steady rhythm. The Strouhal number
   (frequency * diameter / speed) of a lone cylinder at Re = 100 is about 0.165.
   Ours should come out somewhat higher: the grid is only 5 diameters tall and
   wraps around, which squeezes the flow past the cylinder and speeds it up.
   The rhythm drifts at first and only settles after about 20,000 steps, so the
   measurement starts at step 24,000.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import lbm_cpu as lbm


def check_viscosity():
    ny, nx, steps, omega = 64, 8, 1000, 1.25
    nu = (1 / omega - 0.5) / 3
    k = 2 * np.pi / ny
    wave = np.sin(k * np.arange(ny))[:, None] * np.ones((1, nx))
    f = lbm.equilibrium(np.ones((ny, nx)), 0.01 * wave, 0 * wave, np.float64)
    for _ in range(steps):
        f = lbm.step(f, omega)
    _, ux, _ = lbm.moments(f)
    amplitude = 2 * (ux * wave).mean() / 0.01
    measured = -np.log(amplitude) / (k * k * steps)
    error = abs(measured / nu - 1)
    print(f"viscosity: expected {nu:.5f}, measured {measured:.5f} (error {error:.2%})")
    return error < 0.01


def check_shedding():
    nx, ny, u, steps, skip = 400, 100, 0.1, 32000, 24000
    solid = lbm.cylinder(nx, ny)
    omega = lbm.omega_for(ny, 100, u)
    f = lbm.initial_state(nx, ny, u, np.float32)
    probe = []
    for t in range(steps):
        f = lbm.step(f, omega, solid, u)
        if t >= skip:                      # sideways speed at one point in the wake
            g = f[:, ny // 2, nx // 5 + 60]
            probe.append((g[2] + g[5] + g[6] - g[4] - g[7] - g[8]) / g.sum())
    s = np.array(probe) - np.mean(probe)
    up = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
    crossings = up + s[up] / (s[up] - s[up + 1])   # interpolate between steps
    periods = np.diff(crossings)
    strouhal = 2 * (ny // 10) / (periods.mean() * u)
    jitter = periods.std() / periods.mean()
    print(f"shedding: Strouhal {strouhal:.3f}, {len(periods)} periods, "
          f"variation {jitter:.2%}, sideways speed +-{np.abs(s).max() / u:.2f} u_in")
    return 0.16 < strouhal < 0.25 and jitter < 0.02 and np.abs(s).max() > 0.1 * u


if __name__ == "__main__":
    ok = [check_viscosity(), check_shedding()]
    print("PASS" if all(ok) else "FAIL")
    sys.exit(not all(ok))
