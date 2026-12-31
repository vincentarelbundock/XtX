set -eu
base=$1
candidate=$2
d=notes/query-planner/qr-shift
py=python/.venv/bin/python
site=$($py -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4
data=$(mktemp -d)
for pass in '' '-repeat'; do
    if [ -z "$pass" ]; then order='old new'; else order='new old'; fi
    for mode in $order; do
        if [ "$mode" = old ]; then src=$base; else src=$candidate; fi
        R_LIBS="$src/lib" Rscript "$d/fit.R" "$mode" "$data" >"$d/r-$mode$pass.csv"
    done
    for mode in $order; do
        if [ "$mode" = old ]; then src=$base; else src=$candidate; fi
        PYTHONPATH="$src/python/src:$PWD/python/tests:$site" "$py" -S "$d/fit.py" "$mode" "$data" >"$d/python-$mode$pass.csv"
    done
done
