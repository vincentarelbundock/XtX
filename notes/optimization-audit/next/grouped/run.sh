#!/bin/sh
set -eu
p=$(dirname "$0")
d=$(realpath "$1")
export OPENBLAS_NUM_THREADS=1 R_LIBS="$d/lib"
for t in 1 2; do
  export OMP_NUM_THREADS=$t
  for mode in groups rect tails; do
    taskset -c 4,12 Rscript "$p/bench.R" "$t" "$mode" 5 > "$d/$mode$t.csv"
  done
done
python3 "$p/score.py" "$d" > "$d/scores.csv"
