"""Run the CUDA kernels on the CPU and compare them with the reference solver.

The real .cu files are used. Only the launch syntax  kernel<<<grid, block>>>(...)
is rewritten, because an ordinary C++ compiler does not know it. See
tests/fake_cuda/cuda_runtime.h for what this can and cannot find.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

from compare import compare

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"

VERSIONS = {                      # name: (source file, extra compiler flags)
    "naive": ("lbm_cuda_naive.cu", []),
    "fused": ("lbm_cuda_fused.cu", []),
    "fused_aos": ("lbm_cuda_fused.cu", ["-DLAYOUT_AOS"]),
    "twostep": ("lbm_cuda_twostep.cu", []),
}
# 200 x 50 and 203 x 61: the second is not a multiple of any block size, so it
# tests the threads outside the grid. 211 x 57 puts the outlet column of the
# two-step solver alone in its last tile (211 = 7 * 30 + 1).
GRIDS = [(200, 50), (203, 61), (211, 57)]
STEPS = 400


def run(*command, **extra_env):
    subprocess.run([str(c) for c in command], check=True, cwd=ROOT,
                   env={**os.environ, **extra_env})


def build(name):
    source, flags = VERSIONS[name]
    code = (ROOT / "src" / source).read_text()
    code, launches = re.subn(r"(\w+)<<<(.+?), (\w+)>>>\(", r"fake::launch(\2, \3, \1, ", code)
    assert launches > 0, f"no kernel launch found in {source}"
    generated = BUILD / f"fake_{name}.cpp"
    generated.write_text(code)
    program = BUILD / f"fake_{name}"
    run("g++", "-O2", "-std=c++17", "-Itests/fake_cuda", "-Isrc", *flags,
        generated, "-o", program)
    return program


def main():
    BUILD.mkdir(exist_ok=True)
    programs = {name: build(name) for name in VERSIONS}
    ok = True
    for nx, ny in GRIDS:
        size = ["--nx", nx, "--ny", ny, "--steps", STEPS]
        reference = BUILD / "ref.bin"
        run(sys.executable, "src/lbm_cpu.py", *size, "--dtype", "float64", "--out", reference)
        run("build/lbm_cpu", *size, "--out", BUILD / "cpp.bin")
        ok &= compare(reference, BUILD / "cpp.bin")
        for name, program in programs.items():
            result, reverse = BUILD / f"{name}.bin", BUILD / f"{name}_reverse.bin"
            run(program, *size, "--out", result)
            run(program, *size, "--out", reverse, FAKE_CUDA_REVERSE="1")
            ok &= compare(reference, result)
            if result.read_bytes() != reverse.read_bytes():
                print(f"FAIL: {name} depends on the thread order (race condition)")
                ok = False
    print("PASS" if ok else "FAIL")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
