#!/bin/sh
# Enable the grouped partition on narrow requests for the forced full comparison.
# The decision used to score each route (xtx_gram_select) stays unchanged.
set -eu
src=${1:?path to the R package with synchronized src/core}
work=${2:?scratch directory}
mkdir -p "$work/lib"
test ! -e "$work/r"
cp -R "$src" "$work/r"
f="$work/r/src/core/rows.c"
grep -Fq 'return n <= INT_MAX && xtx_gram_large_groups(n, G) && !xtx_gram_select((double) p * p, na, nb);' "$f"
sed -i 's/ && !xtx_gram_select((double) p \* p, na, nb);/;/' "$f"
grep -Fq 'return n <= INT_MAX && xtx_gram_large_groups(n, G);' "$f"
MAKEFLAGS=-j2 R CMD INSTALL --preclean --no-byte-compile --no-docs --no-help -l "$work/lib" "$work/r"
