"""Each rule must find its own reason, and must not fire when it does not apply."""
import pytest

from profiler import explain
from profiler.explain import Facts

HEALTHY = {
    "memory_busy": 20, "l2_busy": 20, "l1_busy": 20, "fma_busy": 40, "useful_bytes": 100,
    "l1_sectors": 1e6, "global_sectors": 1e6, "instructions": 1e7, "threads_per_instruction": 32,
    "cycles_elapsed": 1e6, "cycles_active": 1e6, "cycles_active_most": 1e6, "warps": 8, "time": 1e6,
}


def facts(waiting=None, nanoseconds=1e6, blocks=10_000, stack_bytes=0, **counters):
    return Facts(HEALTHY | counters, waiting or {"selected": 0.7, "wait": 0.3}, nanoseconds, 6000, blocks, 40,
                 stack_bytes)


def first(f):
    return next((reason.title for rule in explain.RULES if (reason := rule(f))), None)


def test_healthy_kernel_has_no_reason():
    assert first(facts()) is None


@pytest.mark.parametrize("words, f", [
    ("Too short", facts(nanoseconds=3000)),
    ("Too few blocks", facts(blocks=4, cycles_active=1e5)),
    ("Uneven blocks", facts(cycles_active=1e5)),
    ("Out of registers", facts({"lg_throttle": 0.9}, global_sectors=1e4, stack_bytes=2048)),
    ("Atomic operations on one address", facts(atomics=9e5, atomics_most=8e5)),
    ("Threads of a warp do different things", facts(threads_per_instruction=8)),
    ("Threads wait for each other", facts({"barrier": 0.5, "selected": 0.5})),
    ("Many small loads", facts(useful_bytes=25, l1_hits=8e5, l1_busy=70)),
    ("Scattered memory access", facts(useful_bytes=20, memory_busy=80)),
    ("Limited by the speed of the GPU's memory", facts(memory_busy=90)),
    ("Limited by calculating: double precision", facts(fp64_busy=90)),
    ("Limited by the first cache", facts(l1_busy=90)),
    ("Waiting for single answers", facts({"long_scoreboard": 0.8, "selected": 0.2})),
])
def test_each_rule_finds_its_reason(words, f):
    assert first(f).startswith(words)


def test_atomics_on_many_addresses_are_fine():
    assert explain.one_atomic(facts(atomics=9e5, atomics_most=3e4)) is None


def test_waiting_for_double_precision_is_not_waiting_for_memory():
    # The GPU gives both the same name, "long scoreboard".
    f = facts({"long_scoreboard": 0.9, "selected": 0.1}, l1_sectors=100, global_sectors=100, fp64_busy=90)
    assert explain.waiting_for_memory(f) is None


def test_missing_counters_count_as_zero():
    f = Facts({"memory_busy": None}, {}, 1e6, 6000, 100, 40, 0)
    assert first(f) is None
