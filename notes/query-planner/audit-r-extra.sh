#!/usr/bin/env bash
# Compare candidate algorithms in the same process. Pass the audit-r.sh work directory.
set -eu
d=$1
dir=notes/query-planner
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for t in ${WORKERS:-1}; do
    export OMP_NUM_THREADS=$t
    R_LIBS="$d/new/lib" taskset -c "${CPUS:-0-3}" Rscript "$dir/audit-r-selection.R" "$d" new "$t" "$d/selection-$t.csv"
done
awk 'FNR==1 && NR>1 {next} {print}' "$d"/selection-*.csv > "$d/audit-r-selection.csv"
