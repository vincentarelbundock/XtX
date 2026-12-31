#!/usr/bin/env bash
set -eu
ulimit -c 0
ulimit -v 33554432
export MALLOC_ARENA_MAX=2 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 BLIS_NUM_THREADS=4
for build in "$@"; do
  routes="plain block"
  if [ "$build" = current ]; then
    routes=plain
    export R_LIBS="$PWD/.dispatch/lib"
    py=(python/.venv/bin/python)
  else
    export R_LIBS="$PWD/.dispatch/${build}lib"
    py=(env PYTHONPATH="$PWD/.dispatch/${build}py:$(echo "$PWD"/python/.venv/lib/python*/site-packages)" python/.venv/bin/python -S)
  fi
  for route in $routes; do
    for tag in ${CASES:-db logit small leverage gramdiag f fg 128 512}; do
      Rscript notes/dispatch/report.R "$build" "$route" "$tag"
      if [ "$tag" != small ]; then
        "${py[@]}" notes/dispatch/report.py "$build" "$route" "$tag"
      fi
    done
  done
done
