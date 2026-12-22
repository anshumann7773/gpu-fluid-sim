"""Loads the simulated samples and turns them into network inputs and targets."""
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parent.parent / "data"
TRAIN = [DATA / f"seen_{seed}.bin" for seed in range(11, 18)]
VALIDATION = [DATA / "seen_18.bin"]      # watched during training
TEST = [DATA / "seen_19.bin"]            # used once, for the final numbers
UNSEEN = [DATA / "unseen.bin"]           # triangles, never shown during training


def load(*paths):
    """Returns Reynolds numbers (n), masks (n, ny, nx) and fields (n, 3, ny, nx)."""
    parts = [load_file(path) for path in paths]
    return tuple(np.concatenate(arrays) for arrays in zip(*parts))


def load_file(path):
    with open(path, "rb") as file:
        nx, ny, n = np.fromfile(file, np.int32, 3)
        reynolds = np.fromfile(file, np.float32, n)
        solid = np.fromfile(file, np.uint8, n * ny * nx).reshape(n, ny, nx).astype(bool)
        fields = np.fromfile(file, np.float32).reshape(n, 3, ny, nx)
    good = np.isfinite(fields).all(axis=(1, 2, 3))
    if not good.all():
        print(f"{path}: skipped {np.sum(~good)} simulations that blew up")
    return reynolds[good], solid[good], fields[good]


def distance_to_obstacle(solid):
    """For every cell, the distance to the nearest solid cell.

    A plain 0/1 mask tells a cell nothing until the network has looked far enough
    to see the obstacle. The distance gives every cell that information at once.
    """
    ny, nx = solid.shape
    y, x = np.mgrid[0:ny, 0:nx]
    sy, sx = np.nonzero(solid)
    dy = np.abs(y[..., None] - sy)
    dy = np.minimum(dy, ny - dy)               # top and bottom are connected
    dx = x[..., None] - sx
    return np.sqrt((dx * dx + dy * dy).min(axis=-1)).astype(np.float32)


def make_inputs(reynolds, solid):
    """Four input channels: obstacle, distance to it, Reynolds number, x position."""
    n, ny, nx = solid.shape
    inputs = np.empty((n, 4, ny, nx), dtype=np.float32)
    for k in range(n):
        inputs[k, 0] = solid[k]
        inputs[k, 1] = distance_to_obstacle(solid[k]) / 32
        inputs[k, 2] = np.log(reynolds[k] / 55)      # 55 is the middle of 20..150 in log scale
        inputs[k, 3] = np.linspace(-1, 1, nx)
    return torch.from_numpy(inputs)


def make_targets(fields):
    """What the obstacle changes: ux - 1, uy and the fluctuation strength."""
    targets = torch.from_numpy(fields.copy())
    targets[:, 0] -= 1
    return targets
