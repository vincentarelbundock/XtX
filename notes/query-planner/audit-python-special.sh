set -eu
d=$1
dir=notes/query-planner
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
for t in 1 4; do
    export OMP_NUM_THREADS=$t
    for r in 1 2; do
        pair="base combined"
        if [ "$r" = 2 ]; then pair="combined base"; fi
        for b in $pair; do
            taskset -c 4-7 python/.venv/bin/python "$dir/audit-python-special.py" "$d" "$b" "$t" "$d/special-$t-$r-$b.csv"
        done
    done
done
python/.venv/bin/python "$dir/guard/compare.py" "$d" special "$dir/audit-python-special.csv"
