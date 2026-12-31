# Run from repository root. Build the variants first using build.sh.
set -eu
d=$1; host=$2; variant=$3; tag=$4
dir=notes/query-planner/guard
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for t in ${WORKERS:-1 4}; do
    export OMP_NUM_THREADS=$t
    for round in ${ROUNDS:-1 2}; do
        pair="base $variant"
        if [ $((round%2)) = 0 ]; then pair="$variant base";fi
        for build in $pair; do
            out="$d/$tag-$host-$t-$round-$build.csv"
            echo "$(date +%T) $out"
            if [ "$host" = py ]; then
                taskset -c 4-7 python/.venv/bin/python "$dir/workloads.py" "$d" "$build" "$t" "$out"
            else
                R_LIBS="$d/$build/lib" taskset -c 0-3 Rscript "$dir/workloads.R" "$d" "$build" "$t" "$out"
            fi
        done
    done
done
