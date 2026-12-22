"""Reads the recorded files and sorts them by kernel."""
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Kernel:
    """All launches of one kernel with about the same number of threads."""
    name: str
    size: int                                       # threads per launch, as a power of two
    launches: list = field(default_factory=list)    # from the trace
    counters: list = field(default_factory=list)    # from the measured launches
    samples: list = field(default_factory=list)     # why it was waiting, for all sizes together
    label: str = ""                                 # the name, with the size if there are several

    @property
    def nanoseconds(self):
        return sum(launch["end"] - launch["start"] for launch in self.launches)

    @property
    def threads(self):
        return sum(threads(launch) for launch in self.launches) / len(self.launches)


@dataclass
class Recording:
    gpu: dict
    kernels: list            # the slowest first
    copies: list
    calls: list              # CUDA functions the CPU called
    clocks: list
    missing: list            # metrics this GPU does not have
    sources: dict            # file -> its lines

    @property
    def work(self):
        """Everything the GPU did, in order."""
        every = [launch for kernel in self.kernels for launch in kernel.launches] + self.copies
        return sorted(every, key=lambda item: item["start"])


def threads(launch):
    total = 1
    for number in launch["grid"] + launch["block"]:
        total *= number
    return total


def short_name(name):
    """'void add<float>(float*, int)' becomes 'add<float>'."""
    name = name.replace("(anonymous namespace)::", "")
    depth = 0
    for position, letter in enumerate(name):
        depth += (letter == "<") - (letter == ">")
        if letter == "(" and depth == 0:
            name = name[:position]
            break
    return re.sub(r"^(void|auto) ", "", name)


def read(folder, mode):
    # A program may start others. The one that used the GPU most wrote the largest file.
    files = sorted(Path(folder).glob(f"{mode}.*jsonl*"), key=lambda path: path.stat().st_size)
    if not files:
        return []
    open_file = gzip.open if files[-1].suffix == ".gz" else open
    with open_file(files[-1], "rt") as file:
        return [json.loads(line) for line in file]


# Bits that nvidia-smi sets while the GPU is slowed down, and which limit it has reached.
CAUSES = {0x04: "power", 0x08: "hardware", 0x20: "temperature", 0x40: "temperature", 0x80: "power"}


def read_clock(folder):
    path = Path(folder) / "clock.csv"
    if not path.exists():
        return []
    clocks = []
    for row in csv.reader(path.read_text().splitlines()):
        try:
            mhz, most, watts, bits = float(row[0]), float(row[1]), float(row[2]), int(row[3], 16)
        except (ValueError, IndexError):
            continue                        # the last line can be cut off
        if bits & 1:
            continue                        # the GPU had nothing to do
        clocks.append({"mhz": mhz, "most": most, "watts": watts,
                       "cause": next((cause for bit, cause in CAUSES.items() if bits & bit), None)})
    return clocks


def load(folder):
    trace = defaultdict(list)
    for line in read(folder, "trace"):
        trace[line["type"]].append(line)
    if not trace["kernel"]:
        raise SystemExit(f"No kernels were recorded in {folder}")

    kernels = {}
    for launch in trace["kernel"]:
        key = short_name(launch["name"]), threads(launch).bit_length() - 1
        kernels.setdefault(key, Kernel(*key)).launches.append(launch)

    missing = []
    for line in read(folder, "counters"):
        if line["type"] == "missing":
            missing.append(line["metric"])
        elif line["type"] == "counters":
            key = short_name(line["name"]), line["threads"].bit_length() - 1
            if key in kernels:
                kernels[key].counters.append(line)

    samples = defaultdict(list)
    for line in read(folder, "samples"):
        if line["type"] == "samples":
            samples[short_name(line["name"])].append(line)
    names = Counter(kernel.name for kernel in kernels.values())
    for kernel in kernels.values():
        kernel.samples = samples[kernel.name]
        size = f" ({kernel.threads:,.0f} threads)" if names[kernel.name] > 1 else ""
        kernel.label = kernel.name + size

    sources = Path(folder) / "sources.json"
    return Recording(
        gpu=trace["gpu"][0] if trace["gpu"] else {},
        kernels=sorted(kernels.values(), key=lambda kernel: -kernel.nanoseconds),
        copies=trace["copy"] + trace["memset"], calls=trace["call"], clocks=read_clock(folder),
        missing=missing, sources=json.loads(sources.read_text()) if sources.exists() else {})
