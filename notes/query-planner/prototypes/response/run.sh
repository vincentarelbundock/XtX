#!/usr/bin/env bash
# Run from repository root. All build products and new timings stay in /tmp.
set -euo pipefail
here="$PWD/notes/query-planner/prototypes/response"
export PATH="$PWD/python/.venv/bin:$PATH"
work=$(mktemp -d /tmp/response-gram.XXXXXX)
echo "Experiment directory $work"
git archive c882c760 python/src python/meson.build python/meson.options python/tests/_frames.py r | tar x -C "$work"
cd "$work"
git apply --unidiff-zero "$here/response.patch"
cp python/src/XtX/core/{structured.c,xtx_core.h} r/src/core/
meson setup obj python
meson compile -C obj -j4
cp obj/_core*.so python/src/XtX/
mkdir lib
MAKEFLAGS=-j4 R CMD INSTALL -l lib r
export PYTHONPATH="$PWD/python/src:$PWD/python/tests:$(python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
export R_LIBS="$PWD/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
# Skip any editable installation hook that would supersede PYTHONPATH.
python -S "$here/checks.py"
taskset -c "${CPUS:-8-11}" python -S "$here/probe.py" >python.csv
taskset -c "${CPUS:-8-11}" Rscript "$here/probe.R" >r.csv
echo "Timings in $work"
