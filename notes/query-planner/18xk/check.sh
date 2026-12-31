#!/usr/bin/env bash
set -eu
d=notes/query-planner/18xk
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
# Run the pilot harness against the installed implementation, no lowering override.
sed -e '/^def trial(/,/^    return base(/d' -e '/^    pl.record =/d' -e "s/,'trial'//" "$d/probe.py" | taskset -c 4-7 python/.venv/bin/python -
