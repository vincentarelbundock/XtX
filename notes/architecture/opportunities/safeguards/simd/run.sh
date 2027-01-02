set -eu
probe=$(dirname "$0")/pairs.c
tmp=$(mktemp -d)
trap 'rm -f "$tmp/pairs" "$tmp/single.h"; rmdir "$tmp"' EXIT
sed -n '/Accelerate the explicit fma/,/^static void column_product/{ /^static void column_product/d; p; }' c/src/reduce.c | sed '$d' > "$tmp/single.h"
for arch in x86-64-v3 x86-64-v4; do
    echo "$arch"
    cc -std=gnu11 -O3 -march="$arch" -ffp-contract=off -DXTX_NO_CONTRACTION=1 \
       -Ic/include -I"$tmp" -fopenmp \
       "$probe" -lm -o "$tmp/pairs"
    "$tmp/pairs"
done
