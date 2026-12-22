# GPU Fluid Simulation + Neural Surrogate

A 2D **Lattice Boltzmann** fluid solver written from scratch in NumPy, C++ and **CUDA**, followed by a **neural surrogate** trained on the simulator's own output.

![Vorticity behind a cylinder](results/vorticity_cpu.png)

*Flow past a cylinder at Re = 100. Red spins anticlockwise, blue clockwise.*

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anshumann7773/gpu-fluid-sim/blob/main/notebooks/colab.ipynb)

| Stage | What | Status |
|---|---|---|
| 1 | Reference solver in NumPy | done |
| 2 | Naive CUDA kernels, one thread per cell | done, GPU timings pending |
| 3 | Fused kernel, memory layout, two steps per memory trip | done, GPU timings pending |
| 4 | Neural surrogate | in progress |

## Run it

```bash
pip install -r requirements.txt
make cpu check                  # no GPU needed, takes about 4 minutes
make cuda && python benchmark.py   # needs an NVIDIA GPU and nvcc
```

## How it works

1. [The Lattice Boltzmann method in simple words](docs/01-how-lbm-works.md)
2. [The three CUDA versions and why each one is faster](docs/02-cuda-versions.md)
