"""Trains the surrogate: python surrogate/train.py --minutes 25

The training stops after the given time, so it fits any machine. The learning
rate follows the clock, not the number of epochs.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from data import TRAIN, VALIDATION, load, make_inputs, make_targets
from model import UNet

ROOT = Path(__file__).resolve().parent.parent
BATCH = 16
PEAK_RATE = 3e-3


def tensors(paths):
    reynolds, solid, fields = load(*paths)
    return make_inputs(reynolds, solid), make_targets(fields)


def augment(inputs, targets):
    """Uses two exact symmetries of the simulation to get new samples for free."""
    if torch.rand(()) < 0.5:                       # mirror top and bottom
        inputs, targets = inputs.flip(2), targets.flip(2).clone()
        targets[:, 1] *= -1                        # upwards becomes downwards
    shift = int(torch.randint(inputs.shape[2], ()))   # move up, wrapping around
    return inputs.roll(shift, 2), targets.roll(shift, 2)


def relative_error(prediction, target):
    """Error of the velocity disturbance (ux - 1, uy), one number per sample."""
    wrong = (prediction[:, :2] - target[:, :2]).flatten(1).norm(dim=1)
    return wrong / target[:, :2].flatten(1).norm(dim=1)


@torch.no_grad()
def predict(model, inputs, device):
    model.eval()
    return torch.cat([model(part.to(device)).cpu() for part in inputs.split(50)])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--minutes", type=float, default=25)
    p.add_argument("--out", type=Path, default=ROOT / "surrogate/weights.pt")
    a = p.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_x, train_y = tensors(TRAIN)
    valid_x, valid_y = tensors(VALIDATION)
    scale = train_y.std(dim=(0, 2, 3), keepdim=True).to(device)   # makes channels comparable

    model = UNet().to(device)
    print(f"{len(train_x)} training samples, "
          f"{sum(w.numel() for w in model.parameters()):,} weights, on {device}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_RATE, weight_decay=1e-2)

    start, epoch, history, progress = time.time(), 0, [], 0.0
    while progress < 1:
        model.train()
        total = 0.0
        batches = torch.randperm(len(train_x)).split(BATCH)
        for batch in batches:
            progress = min(1.0, (time.time() - start) / (60 * a.minutes))
            warm_up = min(1.0, progress / 0.05 + 0.05)
            rate = PEAK_RATE * warm_up * 0.5 * (1 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = rate
            x, y = augment(train_x[batch], train_y[batch])
            loss = ((model(x.to(device)) - y.to(device)) / scale).abs().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        epoch += 1
        error = relative_error(predict(model, valid_x, device), valid_y).median().item()
        history.append({"epoch": epoch, "loss": total / len(batches), "validation_error": error})
        print(f"epoch {epoch}  loss {total / len(batches):.4f}  "
              f"validation error {error:.2%}  {time.time() - start:.0f} s", flush=True)

    torch.save(model.state_dict(), a.out)
    log = {"minutes": a.minutes, "device": device, "epochs": history}
    (ROOT / "results/training.json").write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    main()
