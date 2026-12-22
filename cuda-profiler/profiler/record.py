"""Runs a program with the collector loaded into it, once for each way of measuring."""
import os
import subprocess
import sys
from pathlib import Path

from .metrics import WANTED

ROOT = Path(__file__).resolve().parent.parent
LIBRARY = ROOT / "build/libcollector.so"
MODES = ("trace", "counters", "samples")


def record(command, folder, modes=MODES):
    if not LIBRARY.exists():
        sys.exit("The collector is not built yet. Run: make")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        for old in folder.glob(f"{mode}.*.jsonl"):
            old.unlink()
        print(f"[profiler] run {modes.index(mode) + 1} of {len(modes)}: {mode}", file=sys.stderr)
        environment = os.environ | {
            "CUDA_INJECTION64_PATH": str(LIBRARY),
            "PROFILER_MODE": mode,
            "PROFILER_OUT": str(folder.resolve() / mode),
            "PROFILER_METRICS": ",".join(WANTED),
        }
        # Only the first run may print. The others would repeat the same output.
        quiet = None if mode == modes[0] else subprocess.DEVNULL
        code = subprocess.run(command, env=environment, stdout=quiet).returncode
        if code != 0:
            sys.exit(f"[profiler] the program stopped with code {code}")
        if not list(folder.glob(f"{mode}.*.jsonl")):
            sys.exit("[profiler] nothing was recorded. Does this program use CUDA?")
