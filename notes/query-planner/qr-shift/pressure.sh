set -eu
base=$1
candidate=$2
d=notes/query-planner/qr-shift
py=python/.venv/bin/python
site=$($py -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
echo mode,headroom_MiB,status
for extra in 16 96; do
    for mode in old new; do
        if [ "$mode" = old ]; then src=$base; else src=$candidate; fi
        PYTHONPATH="$src/python/src:$PWD/python/tests:$site" "$py" -S "$d/pressure.py" "$mode" "$extra"
    done
done
