cd "$(dirname "$0")/../cuda-profiler"
make 2>&1 | grep -iE "error|warn"
time timeout 900 python -m profiler run --out /content/p -- build/slow 2>&1 | tail -15
ls -la /content/p
cd /content/p; for f in trace counters samples; do mv $f.*.jsonl $f.jsonl; done
grep -h missing counters.jsonl | sort | uniq -c; grep -h counting counters.jsonl; tail -1 samples.jsonl
echo "==DATA"; tar c *.jsonl | xz -9e | base64 -w0; echo; echo "==END"
