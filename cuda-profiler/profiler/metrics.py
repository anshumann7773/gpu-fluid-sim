"""The hardware counters to read, with a short name for each.

NVIDIA's names say where and how something is counted: unit__what.how. A "sector" is
32 bytes, the smallest piece the caches and the memory move. An "sm" is one processor
of the GPU, and an "smsp" is a quarter of it, which starts at most one instruction per
clock cycle.

Be careful with new ones: on a T4 with driver 580, asking for "sm__cycles_active.max" too
made "useful_bytes" twice as large in every second measured launch. tools/compare_ncu.py
finds such mistakes.

Reading more counters makes each measured kernel run more often.
"""
PEAK = ".avg.pct_of_peak_sustained_elapsed"         # percent of the fastest possible
PIPE = ".avg.pct_of_peak_sustained_active"

METRICS = {
    "time": "gpu__time_duration.sum",                                   # nanoseconds
    "clock": "smsp__cycles_elapsed.avg.per_second",
    # Memory
    "memory_busy": "dram__throughput" + PEAK,
    "memory_read": "dram__bytes_read.sum",
    "memory_written": "dram__bytes_write.sum",
    "l2_busy": "lts__throughput" + PEAK,
    "l2_sectors": "lts__t_sectors.sum",
    "l2_hits": "lts__t_sectors_lookup_hit.sum",
    # Atomic operations, with ("atom") and without ("red") giving back the old value.
    # The L2 cache has many parts, and one address always belongs to the same part.
    "atomics_returning": "lts__t_sectors_op_atom.sum",
    "atomics": "lts__t_sectors_op_red.sum",
    "atomics_returning_most": "lts__t_sectors_op_atom.max",
    "atomics_most": "lts__t_sectors_op_red.max",
    "l1_busy": "l1tex__throughput" + PEAK,
    "l1_sectors": "l1tex__t_sectors.sum",
    "l1_hits": "l1tex__t_sectors_lookup_hit.sum",
    "useful_bytes": "smsp__sass_average_data_bytes_per_sector_mem_global.pct",
    # Traffic to the threads' stacks, which are in slow memory
    "stack_loads": "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "stack_stores": "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    # Calculating, by the unit that does it
    "processor_busy": "sm__throughput" + PEAK,
    "fma_busy": "sm__inst_executed_pipe_fma" + PIPE,                    # float add and multiply
    "alu_busy": "sm__inst_executed_pipe_alu" + PIPE,                    # integers and comparing
    "fp64_busy": "sm__inst_executed_pipe_fp64" + PIPE,                  # double
    "special_busy": "sm__inst_executed_pipe_xu" + PIPE,                 # sin, exp, conversions
    # Threads. A warp is 32 threads that run together.
    "cycles_elapsed": "sm__cycles_elapsed.avg",
    "cycles_active": "sm__cycles_active.avg",
    "warps": "smsp__warps_active.avg.per_cycle_active",
    "warps_ready": "smsp__warps_eligible.avg.per_cycle_active",
    "issuing": "smsp__issue_active.avg.per_cycle_active",
    "instructions": "smsp__inst_executed.sum",
    "threads_per_instruction": "smsp__thread_inst_executed_pred_on_per_inst_executed.ratio",
}
WANTED = list(METRICS.values())
