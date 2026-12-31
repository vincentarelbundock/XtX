#!/usr/bin/env bash
# From the repository root. Use a fresh directory on Linux with CPUs 0-15 available.
set -eu
root=$(realpath "$1")
d=notes/query-planner/speed
bash "$d/build.sh" "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
py=python/.venv/bin/python
site=$($py -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
for b in base new; do
    bash "$d/plain.sh" "$root" "$b"
    R_LIBS="$root/$b/lib" taskset -c 12 Rscript "$d/batch.R" "$root/batch.so" > "$root/batch-$b.csv"
    PYTHONPATH="$root/$b/python/src:$site" taskset -c 8-11 "$py" -S "$d/reuse.py" > "$root/reuse-$b.csv"
done
export OMP_NUM_THREADS=4
R_LIBS="$root/new/lib" taskset -c 8-11 Rscript "$d/memory.R" "$root/rss.so" > "$root/new/metrics/memory-r.csv"
PYTHONPATH="$root/new/python/src:$site" taskset -c 8-11 "$py" -S "$d/memory.py" "$root/rss.so" > "$root/new/metrics/memory-python.csv"
for round in 1 2; do
    bash "$d/paired.sh" "$root" py "$round" & py_pid=$!
    bash "$d/paired.sh" "$root" r "$round"
    wait "$py_pid"
done
python3 notes/query-planner/guard/compare.py "$root" paired "$root/results.csv"
mkdir "$root/focused"
for host in r py; do
    if [ "$host" = r ]; then
        export ONLY=outside,outside_diag,unsupported,numeric,integer,partial,factor_pair,panel,full_and_diag
    else
        export ONLY=numeric,keep,matrix_rhs,designs,coefficients,extreme_tail,many_rhs,nan_tail
    fi
    for round in 3 4; do
        bash "$d/paired.sh" "$root" "$host" "$round"
        mv "$root"/paired-"$host"-*-"$round"-*.csv "$root/focused/"
    done
done
python3 notes/query-planner/guard/compare.py "$root/focused" paired "$root/repeat.csv"
export ONLY=numeric,integer,panel
mkdir "$root/fixed"
for host in r py; do
    for round in 5 6; do
        bash "$d/paired.sh" "$root" "$host" "$round"
        mv "$root"/paired-"$host"-*-"$round"-*.csv "$root/fixed/"
    done
done
python3 notes/query-planner/guard/compare.py "$root/fixed" paired "$root/fixed.csv"
taskset -c 0-3 python3 "$d/panel.py" "$root" > "$root/panel.csv"
