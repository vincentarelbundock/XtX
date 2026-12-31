#!/usr/bin/env bash
# Repository root, fresh scratch directory, Linux CPUs 14,15.
set -eu
export SCRATCH=$(realpath "${1:?empty scratch directory}")
taskset -c 14,15 bash notes/query-planner/panels/selected-build.sh "$SCRATCH"
export R_LIBS="$SCRATCH/lib" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
py="$PWD/python/.venv/bin/python"
export PYTHONPATH="$SCRATCH/python/src:$($py -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
cd notes/query-planner/panels
taskset -c 14,15 "$py" -S selected.py >selected-python.csv 2>"$SCRATCH/python-log"
OMP_NUM_THREADS=1 taskset -c 14,15 Rscript selected.R >selected-r.csv 2>"$SCRATCH/r-log"
for host in python r; do
    echo 'mode,chosen,n,cols,na,nb,block,panel_bytes' > "selected-${host}-trace.csv"
    cat "$SCRATCH/${host}-log" >> "selected-${host}-trace.csv"
done
taskset -c 14,15 "$py" -S selected-directions.py >selected-directions.csv
python3 selected-summary.py
