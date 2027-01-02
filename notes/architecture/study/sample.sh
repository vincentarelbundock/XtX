#!/usr/bin/env bash
# Linux user-space sampling. Retain symbols and percentages only.
ulimit -c 0
set -euo pipefail
s=notes/architecture/study
d=$PWD/.arch/study
arm=$1
export PYTHONPATH=$d/$arm/src/python/src XTX_EXPECT=$d/$arm
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
py=python/.venv/bin/python
"$py" -c "import sys; sys.path.insert(0,'$s'); import fixtures; fixtures.generate('$d/profile',131071,64,'continuous',171,128)"
for op in group joint; do
    out=$d/$arm-$op
    taskset -c 0,2,4,6 perf record -o "$out.perf" -e cycles:u -F 799 -- \
        "$py" "$s/panel.py" "$d/profile" continuous 131071 64 4 45 "$op" > "$out.tsv"
    perf report --stdio --no-children -n --percent-limit 1 -i "$out.perf" --sort dso,symbol |
        grep -E '^[[:space:]]*[0-9.]+%' | sed -E 's/  +/ /g; s/[[:blank:]]+$//' > "$out.txt"
done
