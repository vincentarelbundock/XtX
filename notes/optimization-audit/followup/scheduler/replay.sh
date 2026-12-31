#!/usr/bin/env bash
# From repository root. Affinity masks assume physical cores 0 through 7.
set -eu
d=$(realpath "${1:?fresh scratch directory}")
p=$(dirname "$0")
bash "$p/build.sh" "$d"
export R_LIBS="$d/lib" OMP_PROC_BIND=true OPENBLAS_NUM_THREADS=1
for t in 2 4 8; do
    case "$t" in 2) mask=0,1;; 4) mask=0,1,6,7;; 8) mask=0-7;; esac
    OMP_NUM_THREADS=$t taskset -c "$mask" Rscript "$p/run.R" "$t" 7 > "$d/$t.csv"
done
OMP_NUM_THREADS=8 taskset -c 0-7 Rscript "$p/loops.R" > "$d/loops.csv"
python3 "$p/score.py" "$d/2.csv" "$d/4.csv" "$d/8.csv" > "$d/scores.csv"
