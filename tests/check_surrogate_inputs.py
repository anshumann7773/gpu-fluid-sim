"""The fast distance image must equal the slow, obvious calculation."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "surrogate"))
from data import distance_to_obstacle  # noqa: E402


def slow_distance(solid):
    ny, nx = solid.shape
    y, x = np.mgrid[0:ny, 0:nx]
    sy, sx = np.nonzero(solid)
    dy = np.abs(y[..., None] - sy)
    dy = np.minimum(dy, ny - dy)
    return np.sqrt(((x[..., None] - sx) ** 2 + dy ** 2).min(axis=-1))


def main():
    random = np.random.default_rng(0)
    solid = random.random((20, 24, 40)) < 0.02
    solid[:, 0, 0] = True                            # at least one solid cell each
    fast = distance_to_obstacle(torch.from_numpy(solid)).numpy()
    worst = max(np.abs(a - slow_distance(s)).max() for a, s in zip(fast, solid))
    ok = worst < 1e-5
    print(f"{'PASS' if ok else 'FAIL'}: largest distance error {worst:.1e}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
