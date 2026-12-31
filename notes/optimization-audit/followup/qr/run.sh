#!/bin/sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo batch,pass,n,suspects,kind,rank,calls,max_rhs,max_temp_bytes,max_rel_rdiag_error,median_ms >batch.csv
for pass in 1 2; do
  order='32 8 128 512'
  if [ "$pass" = 2 ]; then order='512 128 8 32'; fi
  for b in $order; do
    R_LIBS="$PWD/lib$b" taskset -c 12 Rscript batch.R "$b" "$pass" >>batch.csv
  done
done
for file in center.R observed.R; do
  R_LIBS="$PWD/lib32" taskset -c 13 Rscript "$file"
done
