#!/bin/bash
# Prints which profiling interfaces work on this machine.
cd "$(dirname "$0")"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
nvcc --version | tail -2; which ncu nsys; ncu --version | tail -1; id -u; grep CapEff /proc/self/status
ls /usr/local/cuda/extras/CUPTI/include 2>/dev/null | head -3; ls /usr/local/cuda/extras/CUPTI/lib64 2>/dev/null | head -20
C=/usr/local/cuda/extras/CUPTI
[ -e $C/include/cupti_range_profiler.h ] || { pip install -q --no-deps --target /content/cupti nvidia-cuda-cupti==13.0.85; C=/content/cupti/nvidia/cu13; }
L=$C/lib64; [ -d $L ] || L=$C/lib
echo "CUPTI in $C"
nvcc -O3 -std=c++17 probe.cu -I$C/include -L$L -l:libcupti.so.13 -l:libnvperf_host.so -lcuda -Xlinker -rpath=$L -o probe || exit 1
for m in activity sass pc "range all"; do ./probe $m > out_${m%% *}.txt 2>&1; echo "exit $?"; grep -v "^  B" out_${m%% *}.txt | cut -c1-220; done
echo == ncu; ncu --metrics dram__read_bytes.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed ./probe none 2>&1 | tail -40
