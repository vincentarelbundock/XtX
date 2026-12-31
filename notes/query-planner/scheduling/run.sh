#!/usr/bin/env bash
# Run from repository root with a fresh empty scratch directory.
set -eu
export SCRATCH=$(realpath "${1:?supply scratch directory}")
bash notes/query-planner/scheduling/build.sh "$SCRATCH"
export R_LIBS="$SCRATCH/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export py="$PWD/python/.venv/bin/python"
export PYTHONPATH="$SCRATCH/python/src:$($py -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
cd notes/query-planner/scheduling
cc -O3 -fopenmp -I"$SCRATCH/c/include" fixed.c -o "$SCRATCH/fixed"
taskset -c 0-3 "$SCRATCH/fixed" > fixed.csv
taskset -c 0-3 Rscript profile.R > r.csv
OMP_NUM_THREADS=4 taskset -c 0-3 "$py" -S python_profile.py > python.csv
OMP_NUM_THREADS=4 taskset -c 0-3 "$py" -S guards.py > interrupts.csv
bash defaults.sh
"$py" -S default.py > default.csv
python3 summary.py
