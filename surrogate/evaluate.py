"""Measures the trained surrogate: python surrogate/evaluate.py [--quick]

Reports the error on obstacles of known kinds and on a kind it has never seen,
next to a simple baseline, and compares its speed with the C++ solver on the
same machine. Also draws results/surrogate.png.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import TEST, TRAIN, UNSEEN, load, make_inputs, make_targets
from model import UNet
from train import predict, relative_error

ROOT = Path(__file__).resolve().parent.parent
CELLS, STEPS = 256 * 64, 40_000          # of one simulation in make_dataset.cpp
MAX_ERROR = 0.25                         # --quick fails above this


def nearest_sample(train_x, train_y, x):
    """Baseline without any learning: the flow of the most similar training case."""
    features, queries = train_x[:, 1:3].flatten(1), x[:, 1:3].flatten(1)
    return train_y[torch.cdist(queries, features).argmin(dim=1)]


def fluctuation_error(prediction, target):
    wrong = (prediction[:, 2] - target[:, 2]).flatten(1).norm(dim=1)
    return wrong.norm() / target[:, 2].norm()      # over all samples: some have none at all


def summary(prediction, target):
    error = relative_error(prediction, target)
    return {
        "velocity_median": error.median().item(),
        "velocity_90th_percentile": error.quantile(0.9).item(),
        "fluctuation": fluctuation_error(prediction, target).item(),
    }


def seconds_per_flow(model, x, device, batch):
    """Median of 20 runs, after some runs to warm up."""
    x = x[:batch].to(device)
    times = []
    with torch.no_grad():
        for _ in range(25):
            start = time.perf_counter()
            model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    return float(np.median(times[5:])) / batch


def simulate_new_flows():
    """Fresh samples from the C++ solver on all cores, and its time per flow."""
    count, path = 8 * len(os.sched_getaffinity(0)), ROOT / "build/new_flows.bin"
    done = subprocess.run(
        ["build/make_dataset", "--count", str(count), "--seed", "99", "--out", str(path)],
        cwd=ROOT, capture_output=True, text=True, check=True)
    return path, float(done.stdout.strip().rsplit("=", 1)[1])


def measure_speed(model, device):
    """Surrogate and solver on this machine, and the surrogate's error on the new flows."""
    path, solver_seconds = simulate_new_flows()
    reynolds, solid, fields = load(path)
    start = time.perf_counter()
    x = make_inputs(reynolds, solid)
    preparation_seconds = (time.perf_counter() - start) / len(x)
    y = make_targets(fields)
    error = relative_error(predict(model, x, device), y).median().item()
    many = x.repeat(64 // len(x) + 1, 1, 1, 1)

    result = {
        "device": device if device == "cpu" else torch.cuda.get_device_name(),
        "input_preparation_ms_per_flow_cpu": 1000 * preparation_seconds,
        "surrogate_ms_per_flow_batch_1": 1000 * seconds_per_flow(model, x, device, 1),
        "surrogate_ms_per_flow_batch_64": 1000 * seconds_per_flow(model, many, device, 64),
        "cpp_solver_ms_per_flow": 1000 * solver_seconds,
        "cpp_solver_threads": len(os.sched_getaffinity(0)),
        "new_flows": len(x),
        "new_flows_velocity_error_median": error,
    }
    if device == "cuda":
        # The fairest opponent on a GPU is our own CUDA solver. Its best measured
        # speed is a limit in its favour: one such small grid cannot reach it alone.
        mlups = json.loads((ROOT / "results/benchmark.json").read_text())["mlups"]
        best = max(mlups["cuda_twostep"].values())
        result["cuda_solver_ms_per_flow_at_best_speed"] = CELLS * STEPS / (best * 1e6) * 1000
    return result


def draw(examples, path):
    """One row per example: simulated ux, predicted ux, and their difference."""
    fig, axes = plt.subplots(len(examples), 3, figsize=(13, 1.12 * len(examples) + 0.4),
                             layout="constrained")
    for row, example in zip(axes, examples):
        true, guess = example["target"][0] + 1, example["prediction"][0] + 1
        for ax, image in zip(row, (true, guess, guess - true)):
            is_difference = ax is row[2]
            colours = plt.get_cmap("RdBu_r" if is_difference else "viridis").copy()
            colours.set_bad("black")
            low, high = (-0.3, 0.3) if is_difference else (-0.3, 1.6)
            ax.imshow(np.ma.array(image, mask=example["solid"]), origin="lower",
                      cmap=colours, vmin=low, vmax=high)
            ax.set(xticks=[], yticks=[])
        row[0].set_ylabel(example["label"], fontsize=9)
    for ax, title in zip(axes[0], ["Simulation (average ux / inlet speed)", "Neural surrogate", "Difference"]):
        ax.set_title(title, fontsize=11)
    fig.colorbar(axes[0, 0].images[0], ax=axes[:, :2], shrink=0.8)
    fig.colorbar(axes[0, 2].images[0], ax=axes[:, 2], shrink=0.8)
    fig.savefig(path, dpi=130)


def measure_error(model, device):
    """Errors on the test sets, next to the baseline, and the comparison image."""
    reynolds, solid, fields = load(*TRAIN)
    train_x, train_y = make_inputs(reynolds, solid), make_targets(fields)

    errors, examples = {}, []
    for name, paths in {"known shapes": TEST, "unseen shapes": UNSEEN}.items():
        reynolds, solid, fields = load(*paths)
        x, y = make_inputs(reynolds, solid), make_targets(fields)
        prediction = predict(model, x, device)
        errors[name] = {
            "samples": len(x),
            "surrogate": summary(prediction, y),
            "nearest training sample": summary(nearest_sample(train_x, train_y, x), y),
        }
        # Show a typical and a bad case of each kind, not the best ones.
        order = relative_error(prediction, y).argsort()
        for title, quantile in (("typical", 0.5), ("bad", 0.9)):
            k = int(order[int(quantile * (len(order) - 1))])
            examples.append({"label": f"{name}\n{title} case\nRe = {reynolds[k]:.0f}",
                             "solid": solid[k], "target": y[k].numpy(),
                             "prediction": prediction[k].numpy()})
    draw(examples, ROOT / "results/surrogate.png")
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quick", action="store_true",
                   help="only speed and the error on a few new flows; needs no data files")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device)
    model.load_state_dict(torch.load(ROOT / "surrogate/weights.pt", map_location=device,
                                     weights_only=True))
    model.eval()

    if not a.quick:
        errors = measure_error(model, device)
        (ROOT / "results/surrogate_error.json").write_text(json.dumps(errors, indent=2) + "\n")
        print(json.dumps(errors, indent=2))
    speed = measure_speed(model, device)
    (ROOT / f"results/surrogate_speed_{device}.json").write_text(json.dumps(speed, indent=2) + "\n")

    print("=== SURROGATE RESULT ===")
    for key, value in speed.items():
        print(f"{key}: {value:.4g}" if isinstance(value, float) else f"{key}: {value}")
    print("=== END ===")
    if speed["new_flows_velocity_error_median"] > MAX_ERROR:
        sys.exit(f"FAILED: the error is above {MAX_ERROR:.0%}, the weights do not fit the code")


if __name__ == "__main__":
    main()
