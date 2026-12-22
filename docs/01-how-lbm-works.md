# How the Lattice Boltzmann Method works

## The big idea

Normal CFD solves the Navier–Stokes equations directly, which is hard math. Lattice Boltzmann takes a different route: it doesn't track the fluid as a smooth liquid. Instead it tracks **packets of particles** moving on a grid. When you average enough of them, they behave exactly like a real fluid.

Every grid cell stores **9 numbers**, `f[0]` to `f[8]`. Each one says *how many particles in this cell are moving in direction i*:

```
  6   2   5
    \ | /
  3 - 0 - 1        0 = resting particles
    / | \          1-4 = straight, 5-8 = diagonal
  7   4   8
```

That's why it's called **D2Q9**: 2 dimensions, 9 directions.

## One time step = 2 main operations

### 1. Collision (steps a to c in the code)
Inside each cell the particles bump into each other and move towards a balanced state called **equilibrium** (`f_eq`). We don't jump there instantly; we move part of the way:

```
f = f + omega * (f_eq - f)
```

`omega` controls how fast this happens. It sets the fluid's **viscosity**: low viscosity means more like water, high means more like honey.

### 2. Streaming (step f in the code)
Every particle packet moves **one cell** in its direction. `f[1]` shifts one cell right, `f[2]` one cell up, and so on.

Then we repeat both operations thousands of times. The code labels its steps a to f: a) density and velocity, b) equilibrium, c) collision, d) bounce-back, e) inlet and outlet, f) streaming.

## The boundaries

- **Inlet (left):** we force fresh fluid to flow in at speed `u_in`.
- **Outlet (right):** we copy the neighbouring column so fluid can leave cleanly.
- **Cylinder:** particles that hit it **bounce back** in the opposite direction (`OPP`). This creates the "no-slip" wall where the fluid sticks to the surface.

## Reading the result

From the 9 numbers per cell we compute:
- **density** `rho` = the sum of all 9
- **velocity** `u` = the sum of each `f` times its direction, divided by `rho`
- **vorticity**: how much the fluid is spinning. Red is anticlockwise, blue is clockwise. That's what the image shows.

The alternating red and blue swirls are a **von Kármán vortex street**. The same effect makes flags flutter and power lines hum in the wind.

## Why this is perfect for a GPU

Look at the collision step: **every cell only needs its own data**. 40,000 cells means 40,000 independent jobs, which is exactly what thousands of GPU threads are built for.

Streaming only needs the **direct neighbours**. That makes memory access the real challenge on the GPU, not the arithmetic. This is where the interesting CUDA optimisation happens in stage 3.

## The key number: MLUPS

**MLUPS = million lattice updates per second** = `cells × steps / seconds / 1,000,000`

Our NumPy version reaches roughly 10 to 15 MLUPS. What the C++ and CUDA versions reach is in the results table of the [README](../README.md).

---

## Check yourself (an interviewer could ask these)

1. What do the 9 numbers in each cell represent?
2. What's the difference between collision and streaming? Which one needs neighbouring cells?
3. What does `tau` (or `omega`) control physically?
4. Why do we add a tiny `sin` wiggle at the start?
5. Why is this method a good fit for GPUs? What will be the bottleneck: compute or memory?
6. What is MLUPS, and why is it a fairer measure than "seconds"?

Try to answer them out loud before reading [02-cuda-versions.md](02-cuda-versions.md).
