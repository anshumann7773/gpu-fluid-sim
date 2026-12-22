P=$(cd "$(dirname "$0")"; pwd); cd $P/../cuda-profiler; rm -rf build; make 2>&1 | grep -iE "error|warn"
bash $P/a.sh
