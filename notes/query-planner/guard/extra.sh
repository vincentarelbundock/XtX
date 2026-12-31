set -eu
d=$1
dir=notes/query-planner/guard
# Reuse the paired drivers with extra cases isolated from the main sweep.
export OPENBLAS_NUM_THREADS=1 RESET_HEAP=1 SHAPE=30003
for t in 1 4; do
 export OMP_NUM_THREADS=$t
 for round in 1 2; do
    pair="base final"; if [ $round = 2 ]; then pair="final base"; fi
    for build in $pair; do
        for host in py r; do
            out="$d/extra-$host-$t-$round-$build.csv"
            echo "$(date +%T) $out"
            if [ "$host" = py ]; then
                taskset -c 4-7 python/.venv/bin/python "$dir/extra.py" "$d" "$build" "$t" "$out"
            else
                R_LIBS="$d/$build/lib" taskset -c 4-7 Rscript "$dir/extra.R" "$d" "$build" "$t" "$out"
            fi
        done
    done
 done
done
