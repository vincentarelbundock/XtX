set -eu
base=$1
candidate=$2
d=notes/query-planner/qr-shift
py=python/.venv/bin/python
site=$($py -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4
echo mode,p,n,rank,pivot_ok,centered,warnings,seconds,max_coef_err,max_resid_err,peak_KiB
for p in 2001 1999 2000 2400; do
    for mode in old new; do
        if [ "$mode" = old ]; then src=$base; else src=$candidate; fi
        PYTHONPATH="$src/python/src:$PWD/python/tests:$site" "$py" -S "$d/boundary.py" "$mode" "$p"
    done
done
