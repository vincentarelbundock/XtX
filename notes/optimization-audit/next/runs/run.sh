#!/bin/sh
# Run from this directory. Host shims come from the earlier structured experiment.
set -eu
src=${1:?core directory}
out=${2:?output directory}
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 OMP_PROC_BIND=true
sed '/^static void test(/,$d' ../../followup/structured/bench.c > "$out/bench.c"
cat cases.c >> "$out/bench.c"
for b in current direct runs; do
  case $b in
     current) cp "$src/src/structured.c" "$out/$b.c";;
     direct) sed '/if (to - from > 1 && F\[from\]/c\    if (0) {' "$src/src/structured.c" > "$out/$b.c";;
     runs) sed '/if (to - from > 1 && F\[from\]/c\    if (1) {' "$src/src/structured.c" > "$out/$b.c";;
  esac
  grep -q 'if (to - from > 1 && F\[from\]' "$src/src/structured.c"
  ${CC:-gcc} ${OPT:--O3} -ffp-contract=off -fopenmp -ffunction-sections -fdata-sections -Wl,--gc-sections \
      ${CPPFLAGS:-} -I"$src/include" "$out/bench.c" "$src/src/rows.c" "$out/$b.c" \
      ${LDFLAGS:-} -lopenblas -lm -o "$out/$b"
done
echo 'build,pass,op,n,levels,layout,base,workers,hits,blocks,trial,ms' > "$out/raw.csv"
pass=0
for b in current direct runs runs direct current; do
   pass=$((pass+1))
   "$out/$b" "$b" "$pass" >>"$out/raw.csv"
done
python3 score.py "$out/raw.csv" > "$out/results.csv"
