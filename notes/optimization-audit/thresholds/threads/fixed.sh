#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export R_LIBS="${1:?supply an unmodified XtX library}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_DYNAMIC=FALSE
unset OMP_NUM_THREADS
echo "seed,available,policy,resolved,operation,block,ms,cpu_ms" >fixed.csv
for seed in 811 812; do
    order="one default all"
    if [ "$seed" = 812 ]; then order="all default one"; fi
    for cpu in 0-15 0-7; do
        for choice in $order; do
            taskset -c "$cpu" Rscript fixed.R "$seed" "$choice" >>fixed.csv
        done
    done
done
