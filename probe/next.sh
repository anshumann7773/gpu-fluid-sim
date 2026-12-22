cd probe; C=/content/cupti/nvidia/cu13; L=$C/lib
nvcc -O3 -std=c++17 probe.cu -I$C/include -L$L -l:libcupti.so.13 -l:libnvperf_host.so -lcuda -Xlinker -rpath=$L -o probe || exit 1
./probe range all > /content/range.txt 2>&1; grep -v "^  B" /content/range.txt
echo ==LIST; grep "^  B" /content/range.txt | wc -l
grep -oE "^  B [0-9] [a-z0-9_]+" /content/range.txt | sed 's/  B //' | grep -vE "pcie|nvl|idc|gcc|cbu|gr__|tex__(f|m)" | tr '\n' ' '
