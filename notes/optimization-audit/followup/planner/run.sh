#!/bin/sh
# From repository root. Point R_LIBS at the disposable build only.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
cd notes/optimization-audit/followup/planner
for f in cells groups reuse; do
    Rscript "$f.R" > "$f.csv"
done
OMP_NUM_THREADS=1 sh rss.sh > rss.csv
python3 summarize.py
