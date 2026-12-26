# GPU Fluid Simulation + Neural Surrogate

[![checks](https://github.com/anshumann7773/gpu-fluid-sim/actions/workflows/checks.yml/badge.svg)](https://github.com/anshumann7773/gpu-fluid-sim/actions/workflows/checks.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anshumann7773/gpu-fluid-sim/blob/main/notebooks/colab.ipynb)
[![Live demo](https://img.shields.io/badge/live_demo-draw_in_the_flow-0b6b57)](https://anshumann7773.github.io/gpu-fluid-sim/)

A 2D fluid solver (Lattice Boltzmann method) written from scratch in **CUDA**, optimised past the memory limit of the GPU, and a **neural network** that learned to predict its results.

![Vortices behind a cylinder](results/flow.gif)

*Flow past a cylinder at Reynolds number 100, computed by this solver. Red spins anticlockwise, blue clockwise.*

## Results

- **Up to 4,843 million cell updates per second** on a Tesla T4, 3.1× the first CUDA version. A second run on another Colab T4 session gave 3,854 (2.5×), most likely because the GPU lowers its clock when it gets warm.
- **14% to 44% above the limit** that the T4's measured memory speed sets for ordinary one-step solvers, by computing two time steps per trip to GPU memory.
- **Checked against published values:** the drag of a cylinder is within about 4%, its vortex rhythm within about 2%. All versions agree with each other to 0.012%.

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

The solver needs 40,000 time steps to find the average flow around one obstacle. A small U-Net (920,000 weights) learns from 2,800 finished simulations and predicts that average flow in a single pass.

![Simulation and surrogate side by side](results/surrogate.png)

*Typical and bad cases (median and 90th percentile of the error), not the best ones.*

| Median error of the velocity disturbance, 200 new flows each | Surrogate | Most similar training flow |
|---|---|---|
| Ellipses and rectangles | **4.9%** | 34% |
| Irregular polygons with 4 to 7 corners | **6.2%** | 47% |
| Triangles, **never trained on** | **12%** | 60% |

**What the first version got wrong.** It was trained only on ellipses and rectangles, and its error on triangles was 43%: it drew the wake almost straight where it really bends to one side. Adding irregular polygons to the training data brought that down to 12%, still without showing it a single triangle. [The full story](docs/03-neural-surrogate.md#the-triangle-problem).

| Time per flow, same 4 CPU threads | |
|---|---|
| C++ solver | 671 ms |
| Surrogate, from obstacle to finished flow | 9 ms (about 75× faster) |

**On a Tesla T4** the surrogate takes 6.2 ms for a single flow, or 0.87 ms per flow when it computes 64 at once. The fair opponent there is our own CUDA solver, which would need at least 105 ms per flow. So the surrogate is about 17× faster for one flow and 120× faster for many. The 105 ms is calculated from the solver's best measured speed, not timed on this small grid.

Creating the simulations and training took about 77 minutes on the 4-thread CPU, so the surrogate pays off there after roughly 7,000 predictions. Raw numbers: [errors](results/surrogate_error.json), [CPU speed](results/surrogate_speed_cpu.json), [T4 speed](results/surrogate_speed_cuda.json).

## Try it in the browser

**[Draw in the flow](https://anshumann7773.github.io/gpu-fluid-sim/)**: draw an obstacle and watch the vortices form behind it. The same method runs live on your own graphics card, written as WebGL shaders ([docs/index.html](docs/index.html), one file, no libraries).

## How it works

Each explanation is written in simple words and ends with questions to test yourself.

1. [The Lattice Boltzmann method](docs/01-how-lbm-works.md): how packets of particles on a grid become a fluid
2. [The CUDA versions](docs/02-cuda-versions.md): why memory is the bottleneck, and how each version moves less data
3. [The neural surrogate](docs/03-neural-surrogate.md): what it learns, how we measure it honestly, and where it fails
4. [Is it right?](docs/04-is-it-right.md): an exact solution, published drag values, and agreement between all versions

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
make data                                                           # all 3,800 simulations, about 42 minutes
python surrogate/train.py --minutes 42 && python surrogate/evaluate.py
```

## How it is tested

| Check | What it proves | Result |
|---|---|---|
| Decaying shear wave | the solver has the right viscosity (exact solution known) | 0.10% error |
| Drag, lift and vortex rhythm of a cylinder | the walls and the wake are right ([details](docs/04-is-it-right.md#2-a-cylinder-compared-with-published-values)) | drag 1.381, published 1.33 to 1.35 |
| All versions against NumPy in double precision | the optimisations did not change the physics | largest velocity difference 0.012% |
| Kernels on the CPU, threads in both orders | no wrong index and no order-dependent result | identical |
| Browser demo against NumPy | the shaders compute the same flow | largest velocity difference 0.0007% |

The kernel check runs the real `.cu` files without a GPU, using a small stand-in for the CUDA runtime ([tests/fake_cuda](tests/fake_cuda/cuda_runtime.h)). It runs on every push.

## Project layout

```
src/lbm_cell.h             the physics of one cell, shared by C++ and CUDA
src/lbm_cpu.py             reference solver (NumPy)
src/lbm_cpu.cpp            fast CPU solver (OpenMP + SIMD)
src/lbm_cuda_naive.cu      stage 2: one kernel per step
src/lbm_cuda_fused.cu      stage 3: one kernel in total
src/lbm_cuda_twostep.cu    stage 3: two time steps per launch
src/bandwidth.cu           measures the GPU's memory speed
src/drag.cpp               drag and lift, compared with published values
docs/index.html            live demo in the browser
surrogate/                 training data, network, training, evaluation, weights
benchmark.py               checks and times every version
tests/  docs/  notebooks/  tools/  results/
```

## Limits

2D only, one GPU, and a simple collision model (BGK) that becomes unstable at high Reynolds numbers. The round obstacle is made of square cells, so its surface is slightly rough. The surrogate knows one obstacle at a time, in one channel size, at Reynolds numbers from 20 to 150.

I built this project with the help of an AI coding assistant.
