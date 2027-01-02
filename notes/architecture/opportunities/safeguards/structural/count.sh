#!/usr/bin/env bash
# Run from repository root. Read one pinned revision, leave checkout unchanged.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive 4f8a233b c | tar x -C "$tmp"
cd "$tmp"
sed -n '/^static inline void add_cell(/,/^}/p' c/src/reduce.c |
    sed 's/void add_cell(/void count_cell(/;s/    xtx_dot_input(dst+k,w,u,v,i);/    if (!w \&\& !u \&\& !v \&\& by.n <= INT64_C(9007199254740992)) dst[k].sum += 1.;\n    else xtx_dot_input(dst+k,w,u,v,i);/' > counted.h
sed -n '/^static void column_product(/,/^}/p' c/src/reduce.c |
    sed '1i XTX_FMA_DISPATCH
         s/void column_product(/void counted(/
         s/add_cell(/count_cell(/g
         s/            xtx_dot_block(dst,w,u,v,m);/            if (!w \&\& !u \&\& !v \&\& by.n <= INT64_C(9007199254740992)) dst->sum += m;\n            else xtx_dot_block(dst,w,u,v,m);/' >> counted.h
cc -std=c11 -O3 -ffp-contract=off -DXTX_NO_CONTRACTION=1 -fopenmp -ffunction-sections -fdata-sections \
    -I. -Ic/include "$here/count.c" -Wl,--gc-sections -lm -o count
./count
