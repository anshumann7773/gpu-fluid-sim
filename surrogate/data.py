"""Loads the simulated samples and turns them into network inputs and targets."""
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parent.parent / "data"
TRAIN = ([DATA / f"basic_{seed}.bin" for seed in range(11, 18)]
         + [DATA / f"polygon_{seed}.bin" for seed in range(31, 38)])
VALIDATION = [DATA / "basic_18.bin", DATA / "polygon_38.bin"]    # watched during training
TEST = {                                                         # only for the final numbers
    "ellipses and rectangles": [DATA / "basic_19.bin"],
    "irregular polygons": [DATA / "polygon_39.bin"],
    "triangles (never trained on)": [DATA / "triangle_2.bin"],
}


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
    """For every cell, the distance to the nearest solid cell. Input: (n, ny, nx).

    A plain 0/1 mask tells a cell nothing until the network has looked far enough
    to see the obstacle. The distance gives every cell that information at once.

    Comparing every cell with every solid cell is slow. Pythagoras splits the
    search: first the nearest solid cell within each row, then the best row.
    """
    n, ny, nx = solid.shape
    x = torch.arange(nx, device=solid.device, dtype=torch.float32)
    y = torch.arange(ny, device=solid.device, dtype=torch.float32)

    # Along each row: the last solid cell to the left, and the next one to the right.
    far = 1e4
    left = torch.where(solid, x, -far).cummax(dim=2).values
    right = torch.where(solid, x, far).flip(2).cummin(dim=2).values.flip(2)
    in_row = torch.minimum(x - left, right - x) ** 2

    # Across rows. Top and bottom are connected, so rows are never far apart.
    dy = (y[:, None] - y).abs()
    dy = torch.minimum(dy, ny - dy) ** 2
    nearest = torch.full_like(in_row, torch.inf)
    for row in solid.any(dim=2).any(dim=0).nonzero().flatten().tolist():   # skip empty rows
        nearest = torch.minimum(nearest, in_row[:, row, None, :] + dy[:, row, None])
    return nearest.sqrt()


def make_inputs(reynolds, solid, device="cpu"):
    """Four input channels: obstacle, distance to it, Reynolds number, x position."""
    solid = torch.as_tensor(solid, device=device)
    reynolds = torch.as_tensor(reynolds, device=device)
    n, ny, nx = solid.shape
    inputs = torch.empty((n, 4, ny, nx), device=device)
    inputs[:, 0] = solid
    inputs[:, 1] = distance_to_obstacle(solid) / 32
    inputs[:, 2] = torch.log(reynolds / 55)[:, None, None]   # 55: middle of 20..150 in log scale
    inputs[:, 3] = torch.linspace(-1, 1, nx, device=device)
    return inputs


def make_targets(fields):
    """What the obstacle changes: ux - 1, uy and the fluctuation strength."""
    targets = torch.from_numpy(fields.copy())
    targets[:, 0] -= 1
    return targets
