#!/bin/sh
set -eu
p=notes/query-planner/speed
w=$(mktemp -d)
cp "${1:-c/src/plan.c}" "$w/base.c"
cp "$w/base.c" "$w/new.c"
patch -s "$w/new.c" <notes/query-planner/cleanup/core.patch
cc -std=c99 -O3 -Wall -Wextra -Ic/include -Dxtx_plan=original -Dxtx_plan_name=original_name -c "$w/base.c" -o "$w/base.o"
for mode in compare-plans planner; do
    cc -std=c99 -O3 -Wall -Wextra -Ic/include "$p/$mode.c" "$w/new.c" "$w/base.o" -o "$w/$mode"
done
"$w/planner" 4096 >"$w/timings.csv"
cat "$w/timings.csv"
"$w/compare-plans" "${GRAPHS:-3000000}" >&2
python3 notes/query-planner/cleanup/core-audit.py "$w/base.c" "$w/new.c" < "$w/timings.csv" >&2
