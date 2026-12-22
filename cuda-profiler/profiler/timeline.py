"""Looks at the whole run: when the GPU worked, and what it waited for in between."""
import bisect
from collections import defaultdict
from dataclasses import dataclass

# What a CUDA call means for a GPU that has nothing to do while the CPU is inside it.
CALLS = (
    ("cudaLaunchKernel", "starting kernels"),
    ("cudaMemcpy", "copying"),
    ("cudaMemset", "copying"),
    ("cudaMalloc", "getting or freeing memory"),
    ("cudaFree", "getting or freeing memory"),
    ("cudaHostAlloc", "getting or freeing memory"),
    ("cudaDeviceSynchronize", "waiting for the GPU"),
    ("cudaStreamSynchronize", "waiting for the GPU"),
    ("cudaEventSynchronize", "waiting for the GPU"),
)
OTHER_CALL = "other CUDA calls"
OWN_CODE = "the program's own code on the CPU"


@dataclass
class Timeline:
    total: int              # nanoseconds from the first to the last thing the GPU did
    busy: int
    idle: dict              # what the CPU was doing meanwhile -> nanoseconds, longest first
    kernels: int            # nanoseconds
    copies: int
    launches: int

    @property
    def idle_share(self):
        return 1 - self.busy / self.total if self.total else 0


def purpose(name):
    return next((what for start, what in CALLS if name.startswith(start)), OTHER_CALL)


def merge(spans):
    """Joins spans that overlap. Several streams can keep the GPU busy at the same time."""
    joined = []
    for start, end in sorted(spans):
        if joined and start <= joined[-1][1]:
            joined[-1][1] = max(joined[-1][1], end)
        else:
            joined.append([start, end])
    return joined


def explain_gaps(gaps, calls):
    """Splits every gap by what the CPU was doing in it."""
    calls = sorted(calls, key=lambda call: call["start"])
    starts = [call["start"] for call in calls]
    idle = defaultdict(int)
    for start, end in gaps:
        covered = start
        # The call before the gap may still be running when the gap begins.
        first = max(bisect.bisect_right(starts, start) - 1, 0)
        for call in calls[first:bisect.bisect_left(starts, end)]:
            begin, stop = max(call["start"], covered), min(call["end"], end)
            if stop > begin:
                idle[purpose(call["name"])] += stop - begin
                idle[OWN_CODE] += begin - covered
                covered = stop
        idle[OWN_CODE] += end - covered
    return dict(sorted(((what, time) for what, time in idle.items() if time), key=lambda x: -x[1]))


def timeline(recording):
    work = merge((item["start"], item["end"]) for item in recording.work)
    gaps = [(before[1], after[0]) for before, after in zip(work, work[1:])]
    return Timeline(
        total=work[-1][1] - work[0][0],
        busy=sum(end - start for start, end in work),
        idle=explain_gaps(gaps, recording.calls),
        kernels=sum(kernel.nanoseconds for kernel in recording.kernels),
        copies=sum(copy["end"] - copy["start"] for copy in recording.copies),
        launches=sum(len(kernel.launches) for kernel in recording.kernels))
