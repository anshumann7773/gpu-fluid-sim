# Is it right?

A colourful picture of vortices proves nothing. A wrong solver can draw nice swirls too. These are the checks, from the simplest to the hardest.

## 1. An exact solution

Take a flow whose speed is a sine wave from bottom to top. Friction makes it fade, and the equations say exactly how fast: `exp(−ν k² t)`, where `ν` is the viscosity and `k` the wave number. We measure the fading and calculate the viscosity from it. The error is 0.10% (`tests/check_physics.py`).

This tests collision and streaming, but no walls.

## 2. A cylinder, compared with published values

People have measured and computed the flow around a cylinder at Reynolds number 100 for decades. Three numbers describe it:

- **Drag coefficient:** how hard the flow pushes the cylinder downstream.
- **Lift coefficient:** how hard the vortices pull it up and down, at most.
- **Strouhal number:** how often the vortices break off.

`src/drag.cpp` measures all three (`make build/drag && build/drag`, about 2 minutes on 4 CPU threads):

| Channel height | Drag | Lift | Strouhal |
|---|---|---|---|
| 5 diameters (as in our standard run) | 1.752 | 0.387 | 0.196 |
| 10 diameters | 1.480 | 0.373 | 0.173 |
| 20 diameters | 1.386 | 0.348 | 0.164 |
| 30 diameters | 1.381 | 0.342 | 0.161 |
| **Published, cylinder standing alone** | **1.33 to 1.35** | **0.28 to 0.37** | **0.163 to 0.165** |

**What this shows:** in the standard channel the numbers are far off, and there is a reason. The top is connected to the bottom, so the flow feels an endless column of cylinders and has to squeeze between them. The taller the channel, the weaker that effect. At 30 diameters the drag is about 2 to 4% above the published values and the Strouhal number about 1 to 2% below.

**What is probably left:** our cylinder is built from square cells, so it is slightly rough. The method also treats the fluid as slightly compressible, which matters a little at our inlet speed. We have not separated these effects.

Published values: Henderson 1995 (drag 1.35), Barkley and Henderson 1996 and Williamson 1996 (Strouhal 0.165 and 0.164), collected in [this paper, table 3](https://arxiv.org/pdf/1609.04364). Ding 2004 and Wu and Shu 2009 (drag 1.325 and 1.334, lift 0.28 and 0.37, Strouhal 0.164 and 0.163), collected in [this paper, table 2](https://arxiv.org/pdf/1901.08766).

### How the force is measured

A packet that hits the cylinder is sent back. It pushes the cylinder once when it arrives and once when it leaves, like a ball bouncing off a wall. So the force is the sum of `2 × packet × direction` over all packets that arrive from the fluid in one time step. This is called **momentum exchange**. No pressure or friction has to be calculated.

## 3. All versions give the same flow

The slow NumPy solver is the reference. The C++ version, all CUDA versions and the [browser demo](index.html) are compared with it, cell by cell:

| Version | Largest velocity difference | Check |
|---|---|---|
| C++ and CUDA on a T4, 3,000 steps | 0.012% | `benchmark.py` |
| CUDA kernels on a CPU, 400 steps | 0.0014% | `tests/check_cuda_logic.py` |
| Browser demo, 300 steps | 0.0007% | `tests/check_demo.py` |

They are not exactly equal, because the reference calculates with 64-bit numbers and the others with 32-bit numbers.

## Check yourself

1. Why is a good-looking picture not enough?
2. Why does the drag fall when the channel gets taller?
3. Why does a bouncing packet push the cylinder twice?
4. Which part of the solver does the sine wave test not check?
5. The drag is still 2 to 4% too high at 30 diameters. What would you try to find out why?
6. Why do 32-bit and 64-bit versions drift apart with more time steps?
