"""Checks the profiler's counters against ncu, NVIDIA's own tool.

Both measure the same launch of the same kernels: `python tools/compare_ncu.py profile`,
where the folder holds a recording of build/slow.
"""
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from profiler.load import load                                              # noqa: E402
from profiler.metrics import METRICS                                        # noqa: E402

LAUNCH = 4                   # which launch of each kernel. The profiler measures the 4th.
COMPARE = ("memory_busy", "memory_read", "l2_busy", "l1_sectors", "useful_bytes", "fma_busy", "fp64_busy",
           "cycles_active", "instructions", "threads_per_instruction")
UNITS = {"Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}


def run_ncu(names):
    """The metrics of the chosen launch of each kernel, as ncu measures them."""
    metrics = ",".join(METRICS[name] for name in COMPARE)
    # Without these two options, ncu fixes the clock and empties the caches before each launch.
    command = ["ncu", "--csv", "--page", "raw", "--metrics", metrics, "--clock-control", "none",
               "--cache-control", "none", "build/slow", *names]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    table = [line for line in output.splitlines() if line.startswith('"')]
    rows = list(csv.DictReader(table))
    units, launches = rows[0], defaultdict(list)
    for row in rows[1:]:
        launches[row["Kernel Name"].split("(")[0]].append(row)
    return {kernel: {name: float(found[LAUNCH - 1][METRICS[name]].replace(",", ""))
                     * UNITS.get(units[METRICS[name]], 1) for name in COMPARE}
            for kernel, found in launches.items()}


def main():
    recording = load(sys.argv[1])
    ours = {kernel.name: kernel.counters[1] for kernel in recording.kernels
            if kernel.name != "tiny" and len(kernel.counters) > 1}
    theirs = run_ncu(sorted(ours))
    results, differences = {}, []
    for kernel in ours:
        print(f"\n{kernel:<28}{'profiler':>16}{'ncu':>16}{'difference':>12}")
        results[kernel] = {}
        for name in COMPARE:
            a, b = ours[kernel][METRICS[name]], theirs[kernel][name]
            results[kernel][name] = [a, b]
            large = max(abs(a), abs(b))
            if large < (1e7 if name == "memory_read" else 1):
                continue                    # next to nothing, and other traffic disturbs it
            differences.append(abs(a - b) / large)
            print(f"  {name:<26}{a:>16,.1f}{b:>16,.1f}{100 * (a - b) / large:>11.1f}%")
    differences.sort()
    print(f"\n{len(differences)} numbers compared. Half of them differ by less than "
          f"{100 * differences[len(differences) // 2]:.1f}%, nine in ten by less than "
          f"{100 * differences[len(differences) * 9 // 10]:.1f}%.")
    Path("results").mkdir(exist_ok=True)
    Path("results/compare_ncu.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
