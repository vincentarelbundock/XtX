#!/bin/sh
set -eu
d=$1
here=$(dirname "$0")
inc=${2:-"$here/../../../../c/include"}
cc -O3 -ffp-contract=off -ffunction-sections -fdata-sections -Wl,--gc-sections -I"$d" -I"$inc" "$here/large.c" -lm -o "$d/large"
echo "n,distinct,limit,map,policy,median_ms,peak_bytes,rss_delta_KiB"
for u in 2 65 4097 32769 250000 1000000; do
  for m in 1 0; do
    for p in 0 5; do
      taskset -c 1 "$d/large" 1000000 "$u" 1000000 "$m" "$p"
    done
  done
done
for u in 2 4097 32769; do
  for p in 0 5; do
    taskset -c 1 "$d/large" 5000000 "$u" 5000000 0 "$p"
    taskset -c 1 "$d/large" 5000000 "$u" 65536 0 "$p"
  done
done
