"""Compare two result files cell by cell: python tests/compare.py a.bin b.bin"""
import sys

import numpy as np


def load(path):
    """Density, ux and uy of a result file, as an array of shape (3, ny, nx)."""
    nx, ny = np.fromfile(path, dtype=np.int32, count=2)
    return np.fromfile(path, dtype=np.float32, offset=8).reshape(3, ny, nx)


def difference(path_a, path_b):
    """Largest velocity difference, relative to the largest speed."""
    a, b = load(path_a), load(path_b)
    if a.shape != b.shape:
        raise ValueError(f"different grids: {a.shape[1:]} and {b.shape[1:]}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("inf")          # a simulation blew up
    return float(np.abs(a[1:] - b[1:]).max() / np.hypot(a[1], a[2]).max())


def compare(path_a, path_b, tolerance=1e-3):
    worst = difference(path_a, path_b)
    ok = worst < tolerance
    print(f"{'PASS' if ok else 'FAIL'}: largest velocity difference {worst:.1e} "
          f"(limit {tolerance:.0e})  {path_a} vs {path_b}")
    return ok


if __name__ == "__main__":
    sys.exit(not compare(sys.argv[1], sys.argv[2]))
