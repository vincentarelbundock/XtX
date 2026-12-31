#!/usr/bin/env bash
# Run at the repository root with an empty scratch directory argument.
set -eu
d=$(realpath "${1:?supply scratch directory}")
mkdir "$d/lib"
cp -r r "$d/"
cp c/src/*.c c/include/*.h "$d/r/src/core/"
cd "$d/r/src"
# Isolate the reduction floor. The test setter otherwise ALSO changes
# interrupt batching, combine partitions and crosstab parallelism.
sed -i 's/1024\.0 \* XTX_RED_MIN_ROWS/1024.0 * 8192/' core/rows.c
sed -i 's@/ XTX_RED_MIN_ROWS@/ 8192@g' core/xtx_core.h core/groups.c
# Expose the last scheduler decision in a single-host-thread experiment.
sed -i '/^static inline int xtx_reduce_threads(/,/^}/s/^    return T;/    extern int last_choice; last_choice = T; return T;/' core/xtx_core.h
sed -i '/^SEXP xtx_min_chunk_rows/i int last_choice = 0;' init.c
sed -i '/^    xtx_len old = xtx_red_min_rows;/a\    if (rows != R_NilValue \&\& asReal(rows) == -1) { int t = last_choice; last_choice = 0; return ScalarInteger(t); }' init.c
cd "$d"
MAKEFLAGS=-j3 R CMD INSTALL --preclean --no-byte-compile --no-docs --no-help -l "$d/lib" "$d/r" >build.log 2>&1 || { tail -15 build.log; exit 1; }
tail -2 build.log
