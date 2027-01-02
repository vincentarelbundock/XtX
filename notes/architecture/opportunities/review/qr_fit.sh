#!/usr/bin/env bash
set -eu
if [[ -n ${QR_ENV:-} ]]; then source "$QR_ENV"; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for step in 1-before 2-after 3-after 4-before; do
    rev=${step#*-}
    PYTHONPATH="$PWD/$rev/python/src:${PYTHONPATH:-}" taskset -c 3 python -S review/qr_fit.py "$rev" > "$tmp/$step.json"
done
taskset -c 3 python -S review/qr_fit.py summarize "$tmp"/*.json > review/qr-fit.tsv
