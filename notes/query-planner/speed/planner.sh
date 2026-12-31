#!/bin/sh
# From repository root, with the earlier plan.c path as argument.
set -eu
src=notes/query-planner/speed
work=$(mktemp -d)
cc -std=c99 -O3 -Wall -Wextra -Ic/include -Dxtx_plan=original -Dxtx_plan_name=original_name -c "$1" -o "$work/base.o"
cc -std=c99 -O3 -Wall -Wextra -Ic/include "$src/planner.c" c/src/plan.c "$work/base.o" -o "$work/planner"
cc -std=c99 -O3 -Wall -Wextra -Ic/include "$src/compare-plans.c" c/src/plan.c "$work/base.o" -o "$work/compare"
"$work/planner" "${MAX_N:-4096}"
"$work/compare" "${GRAPHS:-3000000}" >&2
