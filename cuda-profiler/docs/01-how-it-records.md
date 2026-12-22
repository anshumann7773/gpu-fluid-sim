# 1. How it records

The profiler works on programs that were compiled without it. It has two parts: a C++ library that records, and a Python program that explains.

## Getting into the program

CUDA looks at the environment variable `CUDA_INJECTION64_PATH` when a program uses it for the first time. If the variable names a library, CUDA loads it and calls its function `InitializeInjection`. That is the whole trick, and NVIDIA's own tools can start in the same way.

From there, [injection.cpp](../collector/injection.cpp) uses **CUPTI**, NVIDIA's library for building profilers. It asks CUPTI to call it back when the program gets access to the GPU, loads kernels or launches one.

## Three runs

The three ways of measuring would disturb each other, so the program runs three times.

| Run | What it records | What it costs |
|---|---|---|
| [trace](../collector/trace.cpp) | start and end of every kernel, copy and CUDA call | very little |
| [counters](../collector/counters.cpp) | hardware counters: how busy is the memory, how many threads take part, ... | a measured launch runs dozens of times |
| [samples](../collector/samples.cpp) | which source line the threads are at, and what they wait for | some |

All **times** come from the first run, because it changes the program least. The other two only explain them. So the program has to do the same work each time it runs.

## Why a launch is repeated

A GPU has thousands of things it could count, but only a few counters. To get all the numbers the profiler wants, a T4 has to run the same launch 44 times. CUPTI saves the memory before the first time and puts it back after each, so the program does not notice.

That is slow, so not every launch is measured. For each kernel, the profiler takes launch number 1, 4, 16, 64 and so on. A kernel that is launched 10,000 times is measured 7 times. Launches of very different sizes count as different kernels.

## Sampling

Every 4,096 clock cycles, each processor writes down where one of its groups of threads is and why it is not moving on. One such note says little. Thousands of them show where the time goes, like photos taken at random moments.

The GPU reports a place in the machine code. If the program was compiled with `-lineinfo`, CUPTI can turn it into a source line. The profiler keeps a copy of every kernel's machine code for that.

## What went wrong on the way

- **One wrong name broke everything.** After asking CUPTI for a counter that does not exist, all later ones failed too. Now the profiler first gets the list of the counters this GPU has.
- **Colab has no CUPTI** in its CUDA folder. The `Makefile` also finds the version from `pip`.
- **Freeing too much.** CUPTI gives the same kernel name to many samples. Freeing it for each one crashed the program at the end.

## Questions

1. Why do the times come from the first run and not from the run with the counters?
2. What happens to a program that gives different results each time, for example because it uses the clock for random numbers?
3. Why are launches 1, 4, 16, ... measured, and not simply the first ten?
4. What would go wrong if CUPTI repeated a launch without putting the memory back?
5. Why does the library have to keep the machine code of the kernels?
