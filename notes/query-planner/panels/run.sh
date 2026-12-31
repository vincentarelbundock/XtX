#!/usr/bin/env bash
set -eu
root=$(realpath "$1")
d=notes/query-planner/panels
export PYTHONPATH="$root/python/src:$(python/.venv/bin/python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
export R_LIBS="$root/lib" OMP_WAIT_POLICY=PASSIVE
cc -shared -fPIC -O2 -pthread notes/query-planner/guard/rss.c -o "$root/rss.so"
for b in 1 4; do
    export OPENBLAS_NUM_THREADS=$b OMP_NUM_THREADS=$b
    taskset -c 4-7 python/.venv/bin/python -S "$d/run.py" "$root/rss.so" > "$root/python-$b.csv" 2>"$root/python-$b.log"
    taskset -c 4-7 Rscript "$d/run.R" "$root/rss.so" > "$root/r-$b.csv" 2>"$root/r-$b.log"
done
