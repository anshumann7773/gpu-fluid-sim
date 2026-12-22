pip install -q --no-deps nvidia-cuda-cupti==13.0.85 2>&1 | tail -1
P=$(cd "$(dirname "$0")"; pwd); cd $P/../cuda-profiler
rm -rf build; make 2>&1 | grep -iE "error|warn"
date +%T
timeout 900 python -m profiler run --out /content/p/slow -- build/slow 2>&1
date +%T
timeout 900 python -m profiler run --out /content/p/fixed -- build/fixed 2>&1
python -m profiler compare /content/p/slow /content/p/fixed
date +%T
timeout 900 python tools/compare_ncu.py /content/p/slow 2>&1 | tail -140
date +%T
cp results/compare_ncu.json /content/p/
cd /content/p; for d in slow fixed; do (cd $d; for f in trace counters samples; do mv $f.*.jsonl $f.jsonl; done); done
bash $P/pack.sh slow fixed compare_ncu.json
