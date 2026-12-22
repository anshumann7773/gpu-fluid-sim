P=$(cd "$(dirname "$0")"; pwd); cd /content
cat > nvcc-lines <<'X'
#!/bin/bash
exec nvcc -lineinfo "$@"
X
chmod +x nvcc-lines
[ -d cuda-ai-compiler ] || git clone -q --depth 1 -b claude/project-thread-2kvux5 https://github.com/anshumann7773/cuda-llm-engine cuda-ai-compiler
for r in gpu-fluid-sim cuda-llm-engine; do [ -d $r ] || git clone -q --depth 1 https://github.com/anshumann7773/$r; done
export PYTHONPATH=$P/../cuda-profiler
prof() { n=$1; shift; date +%T; echo "#### $n"; timeout 600 python -m profiler run --out /content/p/$n -- "$@" 2>&1 | tail -45; }
cd /content/gpu-fluid-sim; make cuda NVFLAGS="-O3 -std=c++17 -lineinfo" 2>&1 | grep -i error
for v in naive fused_aos fused twostep; do prof fluid_$v build/lbm_cuda_$v --nx 1600 --ny 400 --steps 2000; done
cd /content/cuda-llm-engine; pip install -q -r requirements.txt 2>&1 | tail -1
make cuda NVFLAGS="-O3 -std=c++17 -lineinfo" 2>&1 | grep -i error
python tools/download_model.py; python tools/export_model.py models/SmolLM2-135M-Instruct
prof llm_first python generate.py "What is gravity?" --engine cuda --tokens 60
prof llm_fast python generate.py "What is gravity?" --engine cuda-fast --tokens 60
cd /content/cuda-ai-compiler; mkdir -p models; ln -sfn /content/cuda-llm-engine/models/SmolLM2-135M-Instruct models/SmolLM2-135M-Instruct
export NVCC=/content/nvcc-lines
sed 's/args.target)/args.target, c.Options(one_launch=False))/; s/^from models.llm/import compiler as c\nfrom models.llm/' generate.py > generate_separate.py
grep -c "one_launch=False" generate_separate.py
prof compiler python generate_separate.py "What is gravity?" --target cuda --tokens 60
date; prof compiler_one python generate.py "What is gravity?" --target cuda --tokens 60
date +%T
cd /content/p; cp --parents fluid_*/report.html llm_*/report.html compiler/report.html /tmp/ 2>/dev/null; du -sh *
bash $P/pack.sh */report.html
