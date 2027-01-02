#!/usr/bin/env bash
# Run in the directory containing before/, after/, and review/.
set -eu
if [[ -n ${QR_ENV:-} ]]; then source "$QR_ENV"; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export QR_GATE="$tmp/gate.so"
cc -std=c11 -O2 -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections -Iafter/c/include -Iafter/c/src review/qr_gate.c -shared -Wl,--gc-sections,-z,defs -lm -o "$QR_GATE"
for step in 1-before 2-after 3-after 4-before; do
    rev=${step#*-}
    PYTHONPATH="$PWD/$rev/python/src:${PYTHONPATH:-}" taskset -c 3 python -S review/qr.py "$rev" > "$tmp/$step.json"
done
taskset -c 3 python -S review/qr.py summarize "$tmp"/*.json > review/qr.tsv
taskset -c 3 python -S review/qr.py adversarial > review/qr-gate.tsv
