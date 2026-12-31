#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export R_LIBS="${1:?supply an unmodified XtX library}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE
echo "seed,available,policy,resolved,operation,block,ms,cpu_ms,cpus" >serial.csv
for seed in 811 812; do
    for cpu in 0-15 0-7; do
        taskset -c "$cpu" Rscript fixed.R "$seed" one | sed "s/$/,$cpu/" >>serial.csv
    done
done
