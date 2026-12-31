#!/usr/bin/env bash
set -eu
# Usage: run.sh OLD_C_DIR NEW_C_DIR OUTPUT_DIR
mkdir -p "$3"
for name in before after; do
    c=$1
    if test "$name" = after; then c=$2; fi
    gcc -O3 -fopenmp -ffunction-sections -fdata-sections -Wl,--gc-sections -I"$c/include" -I"$c/src" "$(dirname "$0")/check.c" "$c/src/keys.c" "$c/src/groups.c" -lm -o "$3/$name"
    "$3/$name" > "$3/$name.bin"
done
cmp "$3/before.bin" "$3/after.bin"
if test "${4:-}" = check; then exit 0; fi
for n in 1 2 3; do
    for name in before after; do
        "$3/$name" time > "$3/$name-$n.txt"
    done
done
