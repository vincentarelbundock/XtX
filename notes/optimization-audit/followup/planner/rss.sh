#!/bin/sh
set -eu
echo 'shape,nk,route,start_MiB,peak_MiB,delta_MiB,checksum'
for s in sparse61 treatment; do
  for k in 1 2; do
    for r in structured rows; do
      Rscript rss.R "$s" "$k" "$r"
    done
  done
done
