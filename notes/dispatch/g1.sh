#!/usr/bin/env bash
set -eu
ulimit -c 0
ulimit -v 33554432
export MALLOC_ARENA_MAX=2
for build in "$@"; do
 for t in 1 4; do
  export OPENBLAS_NUM_THREADS=$t OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t BLIS_NUM_THREADS=$t
  echo "$build $t full fused direct block host gram prediction score asymmetry"
  if [ "$build" = current ]; then
   R_LIBS="$PWD/.dispatch/lib" Rscript notes/dispatch/g1.R
   python/.venv/bin/python notes/dispatch/g1.py
  else
   R_LIBS="$PWD/.dispatch/${build}lib" Rscript notes/dispatch/g1.R
   PYTHONPATH="$PWD/.dispatch/${build}py:$(echo "$PWD"/python/.venv/lib/python*/site-packages)" python/.venv/bin/python -S notes/dispatch/g1.py
  fi
 done
done
