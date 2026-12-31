#!/bin/sh
# bash run.sh <empty output directory>
set -eu
dst=$(realpath "$1")
here=$(dirname "$0")
src=${2:-"$here/../../../../c/src"}
inc=${3:-"$here/../../../../c/include"}
cp "$src/keys.c" "$dst/keys-trial.c"
# Capacity policy only. Do not change hashing, probing, growth trigger or error handling.
sed -e 's/xtx_len size = 128, mask = size - 1;/xtx_len size = policy == 2 ? 2 : 128; if(policy==3) while(size\/2 < n \&\& size\/2 < limit) size *= 2; xtx_len mask=size-1;/' \
-e 's/step < 3 \&\&/policy != 1 \&\& step < 3 \&\&/' \
-e '/static xtx_len rg_hash_rows(/,/^}/s/calloc(/tracked_calloc(/g' \
-e '/static xtx_len rg_hash_rows(/,/^}/s/free(/tracked_free(/g' "$src/groups.c" >"$dst/groups-trial.c"
grep -q 'policy != 1' "$dst/groups-trial.c"
${CC:-cc} -O3 -ffp-contract=off -ffunction-sections -fdata-sections -Wl,--gc-sections -I"$dst" -I"$inc" "$here/bench.c" -lm -o "$dst/bench"
taskset -c 1 "$dst/bench" >"$dst/trials.csv"
taskset -c 1 "$dst/bench" holdout >"$dst/holdout.csv"
sh "$here/large.sh" "$dst" "$inc" > "$dst/large.csv"
