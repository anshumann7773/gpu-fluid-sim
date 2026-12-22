# 2. How it explains

A counter is a number, for example "the memory is 12% busy". The profiler turns such numbers into a reason and a piece of advice. The rules are in [explain.py](../profiler/explain.py), one short function each.

## The rules

They are in order of importance. If most of the GPU has nothing to do, there is no point in discussing its memory.

| Reason | How the profiler sees it |
|---|---|
| Too short | the kernel runs for less than twice the time it takes to start one |
| Too few blocks, or uneven ones | on average, the processors work much less than the busiest one |
| Out of registers | much of the memory traffic is the threads' own stack |
| Atomic operations on one address | most of them go to the same part of the L2 cache |
| Threads do different things | few of the 32 threads of a warp take part in an average instruction |
| Threads wait for each other | many samples are at a barrier |
| Many small loads | each load uses little of what it touches, and most of it is already in the first cache |
| Scattered memory access | the threads use only a few of the bytes they make the memory move |
| Limited by the memory's speed | the memory is more than 60% busy |
| Limited by calculating | one kind of calculating unit is more than 60% busy |
| Limited by the first cache | it is more than 60% busy |
| Waiting for single answers | threads wait for memory, but the memory has time |

The last two lines about memory are a pair, and the difference matters. If the memory is **busy**, only moving fewer bytes helps. If threads **wait** while it is not busy, there are too few requests on the way, and more threads help.

## What could be gained

For some reasons, the profiler also says how much time they cost **at most**. If 4 of 40 processors work, up to 90% of the time could go away. In practice it is often less, because the next limit is waiting behind the first. The report multiplies this by the kernel's share of the whole run and sorts by the result. So a small problem in a large kernel comes before a large problem in a small one.

## Names that mean two things

The GPU's names for waiting are not always clear. `long_scoreboard` stands for waiting for memory, but on a T4 also for waiting for double precision, which has very few units there. The first version told a kernel full of double precision to fix its memory access. Now the rule first checks that the kernel uses memory at all.

## The stack is hard to see

There is a counter for traffic to the threads' stacks, but it showed zero for a kernel that did hardly anything else. So the profiler subtracts: all traffic that reaches the first cache, minus the traffic to ordinary memory.

## The time between kernels

A program can also be slow while no kernel runs. [timeline.py](../profiler/timeline.py) takes every gap in the GPU's work and looks at what the CPU did at that moment: copying, starting kernels, getting memory, or its own code.

## Questions

1. The memory is 15% busy and threads spend 90% of their time waiting for it. What do you change first?
2. Why does "too few blocks" come before all the rules about memory?
3. A kernel could be 10 times faster, but takes 1% of the run. Another could be 1.2 times faster and takes 80%. Which one first, and how much does each bring?
4. Why does the profiler say "at most" and not "you will gain"?
5. Threads use 25% of the bytes that the memory moves. What could the code look like?
