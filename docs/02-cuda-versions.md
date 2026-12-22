# The three CUDA versions

All three compute the same flow. They differ only in how they move data, because that is what limits this program.

## Why memory is the bottleneck

One cell update reads 9 floats and writes 9 floats: `18 × 4 bytes = 72 bytes`. A T4 has a peak memory bandwidth of 320 GB/s, so memory alone allows at most

```
320 GB/s ÷ 72 bytes ≈ 4,400 million cell updates per second (MLUPS)
```

The real limit is lower, because no program reaches peak bandwidth. That is why `bandwidth.cu` measures it: it copies 9 values per cell and does no physics.

The arithmetic is roughly 100 operations per cell. At 4,400 MLUPS that is about 0.4 trillion operations per second, and a T4 can do about 8 trillion. So the processor waits for memory most of the time. The way to go faster is to **move less data**, not to calculate less.

## CUDA words you need

- **Kernel:** a function that thousands of GPU threads run at the same time.
- **Thread:** here, one thread looks after one grid cell.
- **Block:** a group of threads (we use 32 × 8) that run on the same part of the chip and can share fast memory.
- **Device memory:** the big, slow memory of the GPU (16 GB on a T4).
- **Shared memory:** small, fast memory on the chip, shared by one block.

Every kernel starts by working out which cell the thread owns:

```cpp
const int x = blockIdx.x * blockDim.x + threadIdx.x;
```

## Version 1: naive (`lbm_cuda_naive.cu`)

One kernel per step of the method: collide, boundaries, stream. It is the direct translation of the NumPy code.

**Its weakness:** every value travels twice per time step. Collide reads and writes it, then stream reads and writes it again. That is 144 bytes per cell instead of 72.

**Why stream needs a second array:** threads run in no particular order. If a thread wrote its result in place, a neighbour might read the new value when it needed the old one. That is a **race condition**. With two arrays, everyone reads from one and writes to the other, and then we swap the two pointers.

## Version 2: fused (`lbm_cuda_fused.cu`)

The naive version repeats *collide → boundaries → stream*. A repeating chain can be cut anywhere, so we can also run *stream → collide → boundaries*. Now one visit to a cell is enough:

1. fetch the 9 packets arriving from the neighbours (this is the streaming),
2. collide them,
3. store the result.

That is 72 bytes per cell, half the traffic. In theory it is up to 2× faster.

**The detail that makes the results match:** because the chain is cut at a different point, the starting state is shifted by half a step. `to_fused` and `from_fused` in `common.h` correct for that before and after the run.

### Memory layout: SoA or AoS

There are two ways to store 9 numbers per cell:

```
AoS (array of structures):  cell 0: f0 f1 ... f8 | cell 1: f0 f1 ... f8 | ...
SoA (structure of arrays):  f0 of all cells | f1 of all cells | ...
```

The GPU runs threads in groups of 32 called **warps**. When a warp reads `f1`, SoA puts those 32 values side by side, so they arrive in one or two memory transactions. That is a **coalesced** access. With AoS they are 36 bytes apart and spread over many transactions.

CPUs often prefer AoS, because one core handles one cell at a time. The benchmark builds the fused version both ways, so the difference is measured and not just claimed.

## Version 3: two-step (`lbm_cuda_twostep.cu`)

The fused version cannot beat the memory limit, because each step needs its 72 bytes. The next idea is to do **two steps per trip** to device memory. This is called **temporal blocking**.

1. A block of 32 × 16 threads loads its part of the grid and computes step 1 into shared memory.
2. `__syncthreads()` makes every thread wait until all of them have finished step 1.
3. The inner 30 × 14 threads compute step 2 from shared memory and store it.

**The price:** a cell needs its direct neighbours after step 1. At the edge of a tile, those belong to the next block, and blocks cannot see each other's shared memory. So each block also computes a border of one cell. That work is done twice.

**Is it worth it?** Per finished cell and two steps:

| | Reads | Writes | Total |
|---|---|---|---|
| Fused, 2 launches | 2 × 9 | 2 × 9 | 36 floats |
| Two-step | 9 × 512 / 420 ≈ 11 | 9 | 20 floats |

That is about 1.8× less traffic. The gain in practice is smaller, because step 1 of the border costs extra calculation, and `__syncthreads()` costs waiting time.

**Why not simply put the fused version into shared memory?** Each value is read only once per step. A cache only helps if you use something more than once.

## What we measured

On a Tesla T4 in Google Colab, in MLUPS:

| Version | 400 × 100 | 1600 × 400 | 4096 × 1024 |
|---|---|---|---|
| Naive | 2,686 | 1,467 | 1,548 |
| Fused, AoS | 1,977 | 1,917 | 1,959 |
| Fused, SoA | 5,592 | 2,924 | 3,096 |
| Two-step | 6,267 | 4,798 | 4,843 |

`bandwidth.cu` measured 241.8 GB/s, so the limit for one step at a time is `241.8 ÷ 0.072 ≈ 3,359 MLUPS`.

What this tells us, on the largest grid:

- **Fused is 2.0× as fast as naive.** Half the traffic, twice the speed. This confirms that memory is the bottleneck.
- **Fused reaches 92% of the measured limit.** Tuning the arithmetic would gain almost nothing.
- **Two-step is 1.56× as fast as fused, and 44% above the one-step limit.** That is only possible because it moves less data. The traffic alone would allow about 1.8×; the rest is lost to border work and waiting.
- **AoS costs 37% of the speed** with exactly the same arithmetic.

**Why is the small grid faster than the "limit"?** At 400 × 100 both arrays together take 2.9 MB. The T4 has a 4 MB L2 cache, so most reads probably never reach device memory. The limit only applies to grids larger than the cache.

### The same benchmark, a second time

We ran the whole benchmark again on a new Colab T4, with the same kernels. On the 4096 × 1024 grid, in MLUPS:

| Version | First run | Second run |
|---|---|---|
| Naive | 1,548 | 1,551 |
| Fused, AoS | 1,959 | 1,737 |
| Fused, SoA | 3,096 | 3,132 |
| Two-step | 4,843 | 3,854 |
| One-step limit | 3,359 | 3,383 |

Naive and fused barely change, but two-step loses 20%. It is still 14% above the limit.

To find out why, we watched the GPU's clock with `nvidia-smi`. In every sample under load, the T4 drew 66 to 68 W, close to its 70 W limit, and reported that it was lowering its clock for that reason. As it warmed up from 63 to 71 °C, the clock during the two-step runs fell from about 1,000 MHz to 450 MHz, and the speed from 4,834 to 4,646 MLUPS in two short runs. The fused version did not get slower.

The likely explanation: fused waits for memory, and the memory clock stayed at 5,000 MHz, so a slower processor hardly matters. Two-step moves less data and calculates more, so it needs the processor. **Removing one bottleneck exposes the next one.** We did not record the clock during the slow benchmark itself, so this is a well-supported explanation, not a proof.

## How we know the code is correct

- `tests/check_physics.py` compares the reference solver with an exact solution and checks the rhythm of the vortices.
- `tests/check_cuda_logic.py` runs the real kernels on a CPU, with threads in forward and reverse order. Results that change with the order reveal a race condition.
- `benchmark.py` compares every version with the reference on the real GPU before it times anything.

## Check yourself

1. Why is this program limited by memory and not by calculation? Show it with numbers.
2. What happens if you remove the second array and stream in place?
3. Why does the fused version need only half the memory traffic?
4. What is a warp, and what does "coalesced" mean?
5. Why is SoA better on a GPU, although AoS is often fine on a CPU?
6. What would go wrong without `__syncthreads()`?
7. Why do neighbouring tiles overlap in the two-step version? What does that cost?
8. Would three or four steps per trip be even better? (Think about the size of the border and of shared memory.)
9. Why do we time with CUDA events and not simply with a CPU clock around the loop?
10. On the 400 × 100 grid the fused version is faster than the memory limit. How can that be?
11. Why does a warm GPU slow down the two-step version but not the fused one?
