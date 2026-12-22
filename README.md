# GPU Fluid Simulation + Neural Surrogate

[![checks](https://github.com/anshumann7773/gpu-fluid-sim/actions/workflows/checks.yml/badge.svg)](https://github.com/anshumann7773/gpu-fluid-sim/actions/workflows/checks.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anshumann7773/gpu-fluid-sim/blob/main/notebooks/colab.ipynb)

A 2D fluid solver (Lattice Boltzmann method) written from scratch in **CUDA**, optimised past the memory limit of the GPU, and a **neural network** that learned to predict its results.

![Vortices behind a cylinder](results/flow.gif)

*Flow past a cylinder at Reynolds number 100, computed by this solver. Red spins anticlockwise, blue clockwise.*

## Results

- **Up to 4,843 million cell updates per second** on a Tesla T4, 3.1× the first CUDA version. A second run on another Colab T4 session gave 3,854 (2.5×), most likely because the GPU lowers its clock when it gets warm.
- **14% to 44% above the limit** that the T4's measured memory speed sets for ordinary one-step solvers, by computing two time steps per trip to GPU memory.
- **Every version is checked** against a reference solver, which itself is checked against an exact solution.

![Speed of each version](results/benchmark.png)

| Version | What changes | 400 × 100 | 1600 × 400 | 4096 × 1024 |
|---|---|---|---|---|
| NumPy | reference, easy to read | 7 | | |
| C++ | SIMD, 2 CPU threads | 166 | 122 | 111 |
| CUDA naive | one kernel per step of the method | 2,686 | 1,467 | 1,548 |
| CUDA fused, AoS | one kernel, other memory layout | 1,977 | 1,917 | 1,959 |
| CUDA fused, SoA | one kernel, half the memory traffic | 5,592 | 2,924 | 3,096 |
| **CUDA two-step** | two time steps in shared memory | **6,267** | **4,798** | **4,843** |

Million cell updates per second (MLUPS), median of 3 runs, single precision. Tesla T4 and Intel Xeon at 2.0 GHz in Google Colab, nvcc 13.0. Raw numbers: [results/benchmark.json](results/benchmark.json). The table shows the first of two full benchmarks; [the second one and why it differs](docs/02-cuda-versions.md#the-same-benchmark-a-second-time).

The CPU has only 2 threads, so the 44× between the C++ solver and the GPU says as much about that small CPU as about the GPU.

## The neural surrogate

The solver needs 40,000 time steps to find the average flow around one obstacle. A small U-Net (920,000 weights) learns from 1,400 finished simulations and predicts that average flow in a single pass.

![Simulation and surrogate side by side](results/surrogate.png)

*Typical and bad cases (median and 90th percentile of the error), not the best ones.*

| Median error of the velocity disturbance | Surrogate | Most similar training flow |
|---|---|---|
| Ellipses and rectangles, not in the training data | **6.7%** | 33.6% |
| Triangles, a shape it never saw | **43%** | 64% |

**It does not generalise to triangles.** In the last row the wake bends upwards, but the network draws it almost straight. My best guess, not tested yet: ellipses and rectangles look the same after a 180° turn, so their tilt alone tells which way the wake bends. For triangles that rule does not work. More kinds of shapes in the training data would be the first thing to try.

| Time per flow, same 4 CPU threads | |
|---|---|
| C++ solver | 665 ms |
| Surrogate, including input preparation | 39 ms (17× faster) |
| Surrogate, network only | 8 ms |

**On a Tesla T4** the network needs only 0.9 ms per flow (64 at a time), but preparing the input on the CPU takes 52 ms. Our own CUDA solver is the fair opponent there. At its best measured speed it would need about 115 ms, so the surrogate is about 2× faster, and nearly all of its time is the input preparation. The median error on 16 new flows was 5.3%.

Creating the training simulations and training took about 40 minutes on the 4-thread CPU, so the surrogate pays off there after roughly 4,000 predictions. Raw numbers: [errors](results/surrogate_error.json), [CPU speed](results/surrogate_speed_cpu.json), [T4 speed](results/surrogate_speed_cuda.json).

## How it works

Each explanation is written in simple words and ends with questions to test yourself.

1. [The Lattice Boltzmann method](docs/01-how-lbm-works.md): how packets of particles on a grid become a fluid
2. [The CUDA versions](docs/02-cuda-versions.md): why memory is the bottleneck, and how each version moves less data
3. [The neural surrogate](docs/03-neural-surrogate.md): what it learns, how we measure it honestly, and where it fails

## Run it

**On a free GPU:** click the Colab badge above, choose a T4 runtime, then *Runtime > Run all*.

**On your own machine:**

```bash
pip install -r requirements.txt
make cpu check                       # no GPU needed, about 4 minutes
make cuda && python benchmark.py     # needs an NVIDIA GPU and nvcc
```

The surrogate also needs PyTorch (`pip install torch`). The trained weights are included.

```bash
make build/make_dataset && python surrogate/evaluate.py --quick     # try it on new obstacles
make data                                                           # all 2,000 simulations, about 20 minutes
python surrogate/train.py --minutes 21 && python surrogate/evaluate.py
```

## How it is tested

| Check | What it proves | Result |
|---|---|---|
| Decaying shear wave | the solver has the right viscosity (exact solution known) | 0.10% error |
| Vortex rhythm behind the cylinder | the wake settles into a steady rhythm at a plausible frequency | Strouhal number 0.195, steady to 0.01% |
| All versions against NumPy in double precision | the optimisations did not change the physics | largest velocity difference 0.012% |
| Kernels on the CPU, threads in both orders | no wrong index and no order-dependent result | identical |

A lone cylinder at this Reynolds number has a Strouhal number of about 0.165. Ours is higher because the channel is only 5 diameters tall and wraps around, which squeezes the flow.

The last check runs the real `.cu` files without a GPU, using a small stand-in for the CUDA runtime ([tests/fake_cuda](tests/fake_cuda/cuda_runtime.h)). It runs on every push.

## Project layout

```
src/lbm_cell.h             the physics of one cell, shared by C++ and CUDA
src/lbm_cpu.py             reference solver (NumPy)
src/lbm_cpu.cpp            fast CPU solver (OpenMP + SIMD)
src/lbm_cuda_naive.cu      stage 2: one kernel per step
src/lbm_cuda_fused.cu      stage 3: one kernel in total
src/lbm_cuda_twostep.cu    stage 3: two time steps per launch
src/bandwidth.cu           measures the GPU's memory speed
surrogate/                 training data, network, training, evaluation, weights
benchmark.py               checks and times every version
tests/  docs/  notebooks/  tools/  results/
```

## Limits

2D only, one GPU, and a simple collision model (BGK) that becomes unstable at high Reynolds numbers. The round obstacle is made of square cells, so its surface is slightly rough. The surrogate knows one obstacle at a time, in one channel size, at Reynolds numbers from 20 to 150.
