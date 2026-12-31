set -eu
base=$1
candidate=$2
d=notes/query-planner/qr-shift
py=python/.venv/bin/python
site=$($py -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4
for lang in r python; do
(
echo language,build,p,n,workers,shifted,elapsed_s,start_hwm_KiB,peak_KiB,max_abs_err,warnings
for spec in '1999 48 1' '2000 6000 4' '2001 48 1' '2400 7200 4'; do
    for mode in old new; do
        if [ "$mode" = old ]; then src=$base; else src=$candidate; fi
        if [ "$lang" = python ]; then
            PYTHONPATH="$src/python/src:$PWD/python/tests:$site" "$py" -S "$d/wide.py" "$mode" $spec
        else
            R_LIBS="$src/lib" Rscript "$d/wide.R" "$mode" $spec
        fi
    done
done
) >"$d/wide-$lang.csv" &
done
wait
