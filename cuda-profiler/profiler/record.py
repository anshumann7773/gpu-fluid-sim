"""Runs a program with the collector loaded into it, once for each way of measuring."""
import json
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path

from .load import read
from .metrics import WANTED

ROOT = Path(__file__).resolve().parent.parent
LIBRARY = ROOT / "build/libcollector.so"
MODES = ("trace", "counters", "samples")

CLOCK_QUERY = ["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,power.draw,clocks_throttle_reasons.active",
               "--format=csv,noheader,nounits", "--loop-ms=100"]


@contextmanager
def watch_clock(path):
    """The GPU slows down when it gets hot or uses too much power, so note its speed too."""
    with open(path, "w") as file:
        try:
            watcher = subprocess.Popen(CLOCK_QUERY, stdout=file, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            yield
            return
        try:
            yield
        finally:
            watcher.terminate()
            watcher.wait()


def save_sources(folder):
    """Keeps the code next to the measurements, so the report can show it on any computer."""
    sources = {}
    for name in {line["file"] for line in read(folder, "samples") if line.get("file")}:
        try:
            sources[name] = Path(name).read_text(errors="replace").splitlines()
        except OSError:
            pass                            # compiled somewhere else
    (folder / "sources.json").write_text(json.dumps(sources))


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
        with watch_clock(folder / "clock.csv") if mode == "trace" else nullcontext():
            code = subprocess.run(command, env=environment, stdout=quiet).returncode
        if code != 0:
            sys.exit(f"[profiler] the program stopped with code {code}")
        if not list(folder.glob(f"{mode}.*.jsonl")):
            sys.exit("[profiler] nothing was recorded. Does this program use CUDA?")
    if "samples" in modes:
        save_sources(folder)
