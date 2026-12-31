#!/usr/bin/env bash
# Recheck specialized workloads using the latest installed candidate.
# Pass a work directory created by audit-r.sh and the latest R library.
set -eu
d=$1
mkdir -p "$d/updated"
cp -a "$2" "$d/updated/lib"
dir=notes/query-planner
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for t in ${WORKERS:-1 4}; do
    export OMP_NUM_THREADS=$t
    for build in base updated; do
        export R_LIBS="$d/$build/lib"
        for run in repeat prediction; do
            taskset -c "${CPUS:-0-3}" Rscript "$dir/audit-r-$run.R" "$d" "$build" "$t" "$d/$run-r-$t-1-$build.csv"
        done
    done
done
for run in repeat prediction; do
    python3 "$dir/guard/compare.py" "$d" "$run" "$d/audit-r-$run.csv"
done
