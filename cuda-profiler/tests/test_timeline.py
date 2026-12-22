from profiler.load import short_name
from profiler.timeline import OWN_CODE, explain_gaps, merge


def call(name, start, end):
    return {"name": name, "start": start, "end": end}


def test_merge_joins_work_of_several_streams():
    assert merge([(5, 9), (0, 3), (2, 4), (6, 7)]) == [[0, 4], [5, 9]]


def test_gap_is_split_by_what_the_cpu_did():
    calls = [call("cudaMemcpy_v3020", 90, 120), call("cudaLaunchKernel_ptsz", 150, 170)]
    # From 120 to 150 and from 170 to 200 the CPU was in no CUDA call at all.
    assert explain_gaps([(100, 200)], calls) == {
        OWN_CODE: 60, "copying": 20, "starting kernels": 20}


def test_calls_outside_the_gap_do_not_count():
    calls = [call("cudaLaunchKernel_ptsz", 0, 50), call("cudaFree_v3020", 300, 400)]
    assert explain_gaps([(100, 200)], calls) == {OWN_CODE: 100}


def test_every_nanosecond_is_counted_once():
    # Two CPU threads inside CUDA at the same time.
    calls = [call("cudaMalloc_v3020", 100, 160), call("cudaFree_v3020", 120, 200)]
    assert sum(explain_gaps([(100, 200)], calls).values()) == 100


def test_short_name():
    assert short_name("void add<float>(float*, int)") == "add<float>"
    assert short_name("matmul(float*, float const*, int)") == "matmul"
    assert short_name("void run<Op<(Kind)1>, float>(int)") == "run<Op<(Kind)1>, float>"
    assert short_name("(anonymous namespace)::norm(float*)") == "norm"
