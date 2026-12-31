#!/usr/bin/env bash
# From the repository root, pass two R library directories and a fresh work directory.
set -eu
dir=notes/query-planner
d=$3
mkdir -p "$d/base" "$d/new"
cp -a "$1" "$d/base/lib"
cp -a "$2" "$d/new/lib"
cc -O2 -shared -fPIC -pthread "$dir/guard/rss.c" -o "$d/rss.so"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for t in ${WORKERS:-1 4}; do
    export OMP_NUM_THREADS=$t
    for round in ${ROUNDS:-1 2}; do
        pair="base new"
        if [ $((round%2)) = 0 ]; then pair="new base"; fi
        for build in $pair; do
            out="$d/bench-r-$t-$round-$build.csv"
            echo "$(date +%T) $out"
            R_LIBS="$d/$build/lib" taskset -c "${CPUS:-0-3}" Rscript "$dir/audit-r.R" "$d" "$build" "$t" "$out"
        done
    done
done
python3 "$dir/guard/compare.py" "$d" bench "$d/audit-r.csv"
