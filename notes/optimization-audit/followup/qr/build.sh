#!/bin/sh
set -eu
root=$1
cp -r "$root/r" pkg
cp "$root"/c/src/*.c "$root"/c/include/*.h pkg/src/core/
# Ensure a clean first build even if the source package contains old objects.
clean=--preclean
for b in 32 8 128 512; do
  mkdir -p "lib$b"
  sed "s/^#define XTX_QR_BATCH 32 /#define XTX_QR_BATCH $b /" "$root/c/src/chol.c" >pkg/src/core/chol.c
  MAKEFLAGS=-j2 R CMD INSTALL $clean --no-byte-compile --no-docs --no-help --no-test-load -l "$PWD/lib$b" pkg >"build$b.log" 2>&1 || { tail "build$b.log"; exit 1; }
  clean=
done
