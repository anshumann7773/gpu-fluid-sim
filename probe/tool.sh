#!/bin/bash
# Builds the profiler and records the slow examples.
cd "$(dirname "$0")/../cuda-profiler"
make 2>&1 | tail -20
for m in trace counters samples; do echo "== $m"; time timeout 400 python -m profiler run --out /content/p --only $m -- build/slow 2>&1 | tail -15; done
ls -la /content/p; for m in trace counters samples; do echo "== $m"; head -c 1500 /content/p/$m.*.jsonl; done; grep -h missing /content/p/*.jsonl
