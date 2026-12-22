"""The hardware counters to read, with a short name for each.

NVIDIA's names say where and how something is counted: unit__what.how. A "sector" is
32 bytes, the smallest piece the caches and the memory move. An "smsp" is a quarter of
a processor (SM), and starts at most one instruction per clock cycle.
"""
METRICS = {
    "time": "gpu__time_duration.sum",                                   # nanoseconds
    # Memory
    "memory_read": "dram__read_bytes.sum",
    "memory_written": "dram__write_bytes.sum",
    "memory_busy": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "l2_busy": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l2_sectors": "lts__t_sectors.sum",
    "l2_hits": "lts__t_sectors_lookup_hit.sum",
    "l2_atomics": "lts__t_sectors_op_atom.sum",
    "l1_sectors": "l1tex__t_sectors.sum",
    "l1_hits": "l1tex__t_sectors_lookup_hit.sum",
    "useful_bytes": "smsp__sass_average_data_bytes_per_sector_mem_global.pct",
    "stack_sectors": "smsp__sass_sectors_mem_local.sum",
    "global_sectors": "smsp__sass_sectors_mem_global.sum",
    # Processors
    "processor_busy": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "cycles": "smsp__cycles_elapsed.avg",
    "cycles_active": "smsp__cycles_active.avg",
    "active_most": "sm__cycles_active.max",
    "active_average": "sm__cycles_active.avg",
    "issuing": "smsp__issue_active.avg",
    "warps": "smsp__warps_active.avg.per_cycle_active",
    "warps_ready": "smsp__warps_eligible.avg.per_cycle_active",
    # Instructions
    "instructions": "smsp__inst_executed.sum",
    "threads_per_instruction": "smsp__thread_inst_executed_per_inst_executed.ratio",
    "threads_not_skipped": "smsp__thread_inst_executed_pred_on_per_inst_executed.ratio",
    "fp64_instructions": "smsp__inst_executed_pipe_fp64.sum",
    "fp32_instructions": "smsp__inst_executed_pipe_fp32.sum",
    "add32": "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "mul32": "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
    "fma32": "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "add64": "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum",
    "mul64": "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum",
    "fma64": "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum",
}
WANTED = list(METRICS.values())
