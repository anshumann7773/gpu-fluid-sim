"""Turns the measurements of a kernel into reasons why it is not faster.

Every rule below looks for one reason. The rules are in the order in which they matter:
if most of the GPU has nothing to do, there is no point in discussing its memory.
The limits were chosen with the kernels in examples/slow.cu, whose reasons are known.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass

from .metrics import METRICS
from .timeline import OWN_CODE

WARP = 32                    # threads that run together
ATOMICS_PER_CYCLE = 0.3      # a part of the L2 cache can do about one


@dataclass
class Reason:
    title: str
    evidence: str
    advice: str
    waste: float = 0         # about what share of the kernel's time this costs, if known


@dataclass
class Facts:
    """What the rules look at. All counters are averages of the measured launches."""
    counters: dict
    waiting: dict            # what the warps were waiting for -> share of the samples
    nanoseconds: float       # per launch
    launch_cost: float       # nanoseconds the CPU needs to start one kernel
    blocks: float
    processors: int
    stack_bytes: int         # that each thread keeps in slow memory

    def __getattr__(self, name):
        if name in METRICS:
            return self.counters.get(name) or 0
        raise AttributeError(name)


# What the GPU's names for waiting mean. "selected" and "not_selected" are no waiting:
# the warp was started, or was ready but another one was started instead.
WAITING = {
    "long_scoreboard": "an answer from memory",
    "lg_throttle": "room for more requests to memory",
    "short_scoreboard": "shared memory or a special function",
    "mio_throttle": "room for more requests to shared memory",
    "barrier": "other threads at a barrier",
    "membar": "a memory fence",
    "wait": "the previous instruction, for a fixed time",
    "math_pipe_throttle": "a free calculating unit",
    "tex_throttle": "a free texture or double precision unit",
    "branch_resolving": "a jump",
    "no_instructions": "the next instructions to be loaded",
    "imc_miss": "a constant to be loaded",
    "drain": "its last writes, before it can end",
    "dispatch_stall": "the dispatcher",
    "sleeping": "its own sleep",
    "misc": "something else",
}
MEMORY = ("long_scoreboard", "lg_throttle", "drain")


def memory_share(f):
    """Share of the time that warps wait for memory. The same names also stand for
    waiting for double precision, so it counts only if the kernel really uses memory."""
    if f.l1_sectors < 0.02 * f.instructions:
        return 0
    return sum(f.waiting.get(name, 0) for name in MEMORY)


def percent(share):
    return f"{100 * share:.0f}%"


def too_short(f):
    if f.nanoseconds < 2 * f.launch_cost:
        return Reason(
            "Too short: starting it takes about as long as running it",
            f"It runs for {f.nanoseconds / 1000:.1f} µs. The CPU needs {f.launch_cost / 1000:.1f} µs "
            "to start a kernel.",
            "Do more work per launch, or put several small kernels into one.")


def idle_processors(f):
    if not f.cycles_active_most:
        return None
    share = f.cycles_active / f.cycles_active_most
    if share > 0.7:
        return None
    evidence = (f"On average, a processor worked for {percent(share)} of the time that the busiest one "
                f"needed. The launch has {f.blocks:,.0f} blocks for {f.processors} processors.")
    if f.blocks < 2 * f.processors:
        return Reason("Too few blocks: most of the GPU has nothing to do", evidence,
                      "Split the work into more, smaller blocks.", 1 - share)
    return Reason("Uneven blocks: a few take much longer than the rest", evidence,
                  "Give every block about the same amount of work.", 1 - share)


def stack(f):
    # The first cache sees the traffic to ordinary memory and to the stacks.
    if not f.stack_bytes:
        return None
    share = 1 - f.global_sectors / f.l1_sectors if f.l1_sectors else 0
    if share > 0.3 and memory_share(f) > 0.3:
        return Reason(
            "Out of registers: threads keep their variables in slow memory",
            f"{percent(share)} of the memory traffic is the threads' own stack.",
            "Use smaller local arrays, or shared memory for them.",
            share * memory_share(f))


def one_atomic(f):
    total = f.atomics + f.atomics_returning
    most = max(f.atomics_most, f.atomics_returning_most)
    if total and most > 0.5 * total and most > ATOMICS_PER_CYCLE * f.cycles_elapsed:
        return Reason(
            "Atomic operations on one address: threads have to take turns",
            f"{percent(most / total)} of the atomic operations went to the same part of the L2 cache, "
            f"which did {most / f.cycles_elapsed:.1f} per clock cycle. It can do about one.",
            "Add up inside each block first, then do one atomic operation per block.")


def different_paths(f):
    active = f.threads_per_instruction
    if 0 < active < 0.75 * WARP:
        return Reason(
            "Threads of a warp do different things",
            f"Only {active:.1f} of the {WARP} threads in a warp take part in an average instruction. "
            "The others wait.",
            "Bring threads with the same path or the same number of rounds together, for example by sorting.",
            1 - active / WARP)


def barriers(f):
    share = f.waiting.get("barrier", 0)
    if share > 0.3:
        return Reason(
            "Threads wait for each other",
            f"{percent(share)} of the time, a warp is waiting at a barrier.",
            "Use fewer __syncthreads(), or give the threads of a block equal work between them.", share)


def small_loads(f):
    useful, repeated = f.useful_bytes / 100, f.l1_hits / f.l1_sectors if f.l1_sectors else 0
    if useful < 0.6 and repeated > 0.5 and (f.l1_busy > 40 or memory_share(f) > 0.3):
        return Reason(
            "Many small loads: the same data is fetched again and again",
            f"A load uses {percent(useful)} of the bytes it touches, and {percent(repeated)} of the requests "
            "find their data already in the first cache.",
            "Load several neighbouring numbers with one instruction, for example as int or float4.")


def scattered(f):
    # The percentage says how much of every 32-byte piece the threads asked for.
    useful = f.useful_bytes / 100
    busy = max(f.memory_busy, f.l2_busy) / 100
    if f.global_sectors and useful < 0.6 and busy > 0.4:
        return Reason(
            "Scattered memory access: most of what is fetched is never used",
            f"Threads use {percent(useful)} of the bytes that they make the memory move.",
            "Let neighbouring threads read neighbouring addresses, for example one array per field "
            "instead of an array of structs.", (1 - useful) * busy)


def memory_speed(f):
    if f.memory_busy > 60:
        speed = (f.memory_read + f.memory_written) / f.time if f.time else 0
        return Reason(
            "Limited by the speed of the GPU's memory",
            f"The memory is busy {f.memory_busy:.0f}% of the time and moves {speed:.0f} GB/s.",
            "Move fewer bytes: smaller number formats, fewer passes over the data, or reuse from cache.")


UNITS = (
    ("fp64_busy", "double precision", "Use float if its precision is enough. "
     "GPUs that are not made for science have few units for double."),
    ("fma_busy", "float calculations", "This is close to the best this GPU can do. "
     "Only fewer calculations would help."),
    ("alu_busy", "integer calculations", "Do less index arithmetic, for example by moving it out of loops."),
    ("special_busy", "special functions and conversions", "Use fewer sin, exp, divisions and conversions."),
)


def calculating(f):
    name, unit, advice = max(UNITS, key=lambda unit: getattr(f, unit[0]))
    busy = getattr(f, name)
    if busy > 60:
        return Reason(f"Limited by calculating: {unit}",
                      f"The units for {unit} are busy {busy:.0f}% of the time.", advice)


def shared_memory(f):
    if f.l1_busy > 60:
        return Reason(
            "Limited by the first cache and shared memory",
            f"They are busy {f.l1_busy:.0f}% of the time.",
            "Keep values in registers, and read several numbers with one instruction.")


def waiting_for_memory(f):
    share = memory_share(f)
    if share > 0.4 and f.memory_busy <= 60:
        return Reason(
            "Waiting for single answers from memory, while the memory itself has time",
            f"Warps spend {percent(share)} of their time waiting for data, but the memory is only "
            f"{f.memory_busy:.0f}% busy. {f.warps:.1f} warps run on each quarter of a processor.",
            "Keep more requests on the way at once: more threads, or independent reads in each thread.")


RULES = (too_short, idle_processors, stack, one_atomic, different_paths, barriers, small_loads,
         scattered, memory_speed, calculating, shared_memory, waiting_for_memory)


def average(kernel):
    """Averages the counters of the measured launches."""
    result = {}
    for name, metric in METRICS.items():
        values = [c[metric] for c in kernel.counters if c.get(metric) is not None]
        result[name] = sum(values) / len(values) if values else None
    return result


def waiting(kernel):
    """What the warps were doing when the GPU looked -> share of all samples."""
    samples = Counter()
    for line in kernel.samples:
        if not line["stuck"]:
            samples[line["reason"]] += line["samples"]
    total = samples.total()
    return {reason: count / total for reason, count in samples.most_common()} if total else {}


def lines(kernel):
    """The source lines the warps were at: (file, line, share, most common reason)."""
    where = defaultdict(Counter)
    for line in kernel.samples:
        if not line["stuck"] and line["line"]:
            where[line["file"], line["line"]][line["reason"]] += line["samples"]
    total = sum(counts.total() for counts in where.values())
    result = [(file, number, counts.total() / total, counts.most_common(1)[0][0])
              for (file, number), counts in where.items()]
    return sorted(result, key=lambda line: -line[2])


def launch_cost(recording):
    """What a launch costs the CPU in this program. The median, because the first
    launches of a kernel also load it."""
    times = sorted(call["end"] - call["start"] for call in recording.calls
                   if call["name"].startswith("cudaLaunchKernel"))
    return times[len(times) // 2] if times else 0


def facts(kernel, recording):
    blocks = [launch["grid"][0] * launch["grid"][1] * launch["grid"][2] for launch in kernel.launches]
    return Facts(average(kernel), waiting(kernel), kernel.nanoseconds / len(kernel.launches),
                 launch_cost(recording), sum(blocks) / len(blocks), recording.gpu.get("processors", 1),
                 max((counters["stack_bytes"] for counters in kernel.counters), default=0))


def explain(kernel, recording):
    """All reasons that apply to a kernel, the most important first."""
    f = facts(kernel, recording)
    found = [reason for rule in RULES if (reason := rule(f))]
    if found:
        return found
    if not kernel.counters:
        return [Reason("Not measured", "This kernel has no hardware counters.", "")]
    top = next((name for name in f.waiting if name in WAITING), None)
    return [Reason("No single reason stands out",
                   f"Warps wait mostly for {WAITING[top]}." if top else "", "")]


def explain_program(line, recording):
    """Reasons that concern the whole program and not one kernel."""
    found = []
    if line.idle_share > 0.1:
        what, time = next(iter(line.idle.items()))
        advice = {
            OWN_CODE: "Prepare the next work while the GPU is still busy, or move this work to the GPU.",
            "copying": "Copy less often and more at once, and use pinned memory (cudaMallocHost).",
            "starting kernels": "Start fewer, larger kernels, and do not wait for each one.",
            "getting or freeing memory": "Get the memory once, before the main loop.",
            "waiting for the GPU": "Start the next kernels before waiting for the earlier ones.",
        }.get(what, "")
        found.append(Reason(
            f"The GPU has nothing to do {percent(line.idle_share)} of the time",
            f"{percent(time / (line.total - line.busy))} of that time goes to {what}.",
            advice, line.idle_share))
    slow = [copy for copy in recording.copies if "pageable" in (copy.get("from"), copy.get("to"))]
    time = sum(copy["end"] - copy["start"] for copy in slow)
    if time > 0.05 * line.total:
        found.append(Reason(
            "Copies between CPU and GPU use ordinary memory",
            f"{len(slow):,} copies take {percent(time / line.total)} of the time.",
            "Use pinned memory (cudaMallocHost). The driver then does not have to copy everything twice.",
            time / line.total))
    if recording.clocks:
        speed = sum(clock["mhz"] / clock["most"] for clock in recording.clocks) / len(recording.clocks)
        causes = sorted({clock["cause"] for clock in recording.clocks if clock["cause"]})
        if speed < 0.9 and causes:
            found.append(Reason(
                "The GPU lowers its clock",
                f"It runs at {percent(speed)} of its highest speed because of its {' and '.join(causes)} limit.",
                "Expect timings to vary. Compare versions in the same session, one after the other."))
    return found
