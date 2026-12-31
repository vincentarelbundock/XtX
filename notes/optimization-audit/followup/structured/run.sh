#!/bin/sh
# Run from this folder. Inputs are a clean copy of c/ and a scratch directory.
set -eu
src=${1:?path to c}
dst=${2:?scratch directory}
mkdir -p "$dst"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
compile() {
  name=$1 tile=$2 moment=$3 fill=$4
  sed -e "s/^#define PRODUCT_TILE .*/#define PRODUCT_TILE $tile/" \
      -e "s/^#define MOMENT_BUDGET .*/#define MOMENT_BUDGET $moment/" \
      -e "s/^#define FILL_ENTRIES .*/#define FILL_ENTRIES $fill/" \
      "$src/src/structured.c" >"$dst/$name.c"
  ${CC:-gcc} -O3 -fopenmp -ffunction-sections -fdata-sections -Wl,--gc-sections \
      ${CPPFLAGS:-} -I"$src/include" bench.c "$src/src/rows.c" "$dst/$name.c" \
      ${LDFLAGS:-} -lopenblas -lm -o "$dst/$name"
}
compile current 512 16777216.0 4194304
compile short 256 4194304.0 1048576
compile shared 512 8388608.0 8388608
compile whole 65536 1e30 1073741824
echo 'build,op,n,p,k,threads,rep,ms,gap_ms,polls,peak_bytes,hash' >"$dst/raw.csv"
for build in current short shared whole whole shared short current; do
  "$dst/$build" "$build" >>"$dst/raw.csv"
done
python3 summarize.py "$dst/raw.csv" >"$dst/timings.csv"
for build in current short shared whole; do
  VERIFY=1 "$dst/$build" "$build" >"$dst/$build.verify"
  cut -d, -f2-6,12 "$dst/$build.verify" >"$dst/$build.check"
  cmp "$dst/current.check" "$dst/$build.check"
done
