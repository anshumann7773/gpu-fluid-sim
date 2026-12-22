pip install -q --no-deps nvidia-cuda-cupti==13.0.85 2>&1 | tail -1
grep -oE "^  B [0-9] [a-z0-9_]+" /content/range.txt | sed 's/  B . //' | grep -E "^(sm|smsp)__|__throughput|__ratio" | grep -vE "cycles_in_|_tex|surface|memdesc|srcnode|srcunit" | tr '\n' ' '
bash probe/tool.sh
