"""Check and time every version, and write the numbers to results/benchmark.json.

    make cpu cuda && python benchmark.py

Without an NVIDIA GPU only the CPU versions run.
"""
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tests"))
from compare import compare, difference  # noqa: E402

GRIDS = [(400, 100), (1600, 400), (4096, 1024)]
REPEATS = 3                         # the median is reported
GPU_WORK, CPU_WORK = 8e9, 1.5e9     # cell updates per run: a few seconds each
NUMPY_STEPS = 500

CUDA_VERSIONS = ["cuda_naive", "cuda_fused_aos", "cuda_fused", "cuda_twostep"]
CHECK_STEPS = 3000


def run(*command):
    """Run a program and turn its last line "a=1 b=2" into a dictionary."""
    done = subprocess.run([str(c) for c in command], cwd=ROOT, capture_output=True, text=True)
    if done.returncode != 0:
        sys.exit(f"FAILED: {' '.join(map(str, command))}\n{done.stdout}{done.stderr}")
    return dict(item.split("=", 1) for item in done.stdout.split("\n")[-2].split())


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def gpu_name():
    if not shutil.which("nvidia-smi"):
        return None
    query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    done = subprocess.run(query, capture_output=True, text=True)
    return done.stdout.strip().splitlines()[0] if done.returncode == 0 else None


def check_results(versions):
    """Every version must give the flow of the NumPy reference solver."""
    size = ["--nx", 400, "--ny", 100, "--steps", CHECK_STEPS]
    run(sys.executable, "src/lbm_cpu.py", *size, "--dtype", "float64",
        "--out", "build/reference.bin")
    errors = {}
    for version in versions:
        out = f"build/{version}_check.bin"
        run(f"build/lbm_{version}", *size, "--out", out)
        if not compare(ROOT / "build/reference.bin", ROOT / out):
            sys.exit(f"FAILED: {version} does not match the reference solver")
        errors[version] = difference(ROOT / "build/reference.bin", ROOT / out)
    return errors


def measure(version, nx, ny):
    work = GPU_WORK if version.startswith("cuda") else CPU_WORK
    steps = min(200_000, int(work / (nx * ny)) // 2 * 2)
    size = ["--nx", nx, "--ny", ny, "--steps", steps, "--out", "build/timing.bin"]
    runs = [float(run(f"build/lbm_{version}", *size)["mlups"]) for _ in range(REPEATS)]
    return statistics.median(runs)


def main():
    sys.stdout.reconfigure(line_buffering=True)     # show each line as it happens
    gpu = gpu_name()
    versions = ["cpu"] + (CUDA_VERSIONS if gpu else [])
    result = {
        "gpu": gpu,
        "cpu": f"{cpu_name()}, {len(os.sched_getaffinity(0))} threads",
        "max_difference_to_reference": check_results(versions),
        "mlups": {},
    }
    if gpu:
        limit = run("build/bandwidth")
        result["memory_gb_per_s"] = float(limit["gb_per_s"])
        result["one_step_limit_mlups"] = float(limit["mlups_limit"])

    numpy = run(sys.executable, "src/lbm_cpu.py", "--steps", NUMPY_STEPS,
                "--out", "build/timing.bin")
    result["mlups"]["numpy"] = {"400x100": float(numpy["mlups"])}
    for version in versions:
        print(f"timing {version} ...")
        result["mlups"][version] = {f"{nx}x{ny}": measure(version, nx, ny) for nx, ny in GRIDS}

    out = ROOT / "results" / ("benchmark.json" if gpu else "benchmark_cpu_only.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")

    print("\n=== BENCHMARK RESULT ===")
    print(f"GPU: {gpu or 'none, CPU versions only'}")
    print(f"CPU: {result['cpu']}")
    if gpu:
        print(f"memory copy speed: {result['memory_gb_per_s']:.1f} GB/s "
              f"= limit of {result['one_step_limit_mlups']:.0f} MLUPS for one-step solvers")
    print(f"{'MLUPS':<16}" + "".join(f"{f'{nx}x{ny}':>12}" for nx, ny in GRIDS) + "   difference")
    for version, speeds in result["mlups"].items():
        speeds = [speeds.get(f"{nx}x{ny}") for nx, ny in GRIDS]
        cells = "".join(f"{s:>12.1f}" if s else f"{'-':>12}" for s in speeds)
        error = result["max_difference_to_reference"].get(version)
        print(f"{version:<16}{cells}   " + (f"{error:.1e}" if error is not None else "reference"))
    print("=== END ===")


if __name__ == "__main__":
    main()
