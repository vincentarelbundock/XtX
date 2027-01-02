#!/usr/bin/env bash
# From repository root with the matching study install active.
set -eu
here=$(dirname "$0")
tmp=$(mktemp -d)
trap 'rm -f "$tmp/decision.so"; rmdir "$tmp"' EXIT
cc -std=gnu11 -O3 -ffp-contract=off -DXTX_NO_CONTRACTION=1 -fopenmp -fPIC \
   -shared -fvisibility=hidden -ffunction-sections -fdata-sections -Wl,--gc-sections \
   -Ic/include -Ic/src "$here/decision.c" c/src/exact.c -lm -o "$tmp/decision.so"
for f in 1 2; do
    DECISION="$tmp/decision.so" python/.venv/bin/python "$here/newton.py" \
        --method prepared --threads 1 --blas 1 --factors "$f" --n 200000
done
