#!/usr/bin/env bash
# Run from the repository root with a fresh temporary directory.
set -eu
root=$(realpath "$1")
export PATH="$PWD/python/.venv/bin:$PATH"
make sync-check
cp notes/query-planner/speed/baseline.patch "$root/"
cc -shared -fPIC -O2 -pthread notes/query-planner/guard/rss.c -o "$root/rss.so"
cp notes/query-planner/{plain-probe/full,speed/batch}.c "$root"
(cd "$root"; export PKG_LIBS="$(R CMD config BLAS_LIBS)"; R CMD SHLIB full.c; R CMD SHLIB batch.c)
for build in base new; do
    d=$root/$build
    mkdir -p "$d/lib" "$d/python"
    cp -R r c "$d/"
    cp -R python/{src,meson.build,meson.options} "$d/python/"
    if [ "$build" = base ]; then
        (cd "$d"; git apply "$root/baseline.patch")
        for dest in "$d/r/src/core" "$d/python/src/XtX/core"; do
            cp "$d"/c/src/*.c "$d"/c/include/*.h "$dest/"
        done
    fi
    MAKEFLAGS=-j5 R CMD INSTALL --preclean -l "$d/lib" "$d/r"
    meson setup "$d/obj" "$d/python" --buildtype=release
    meson compile -C "$d/obj" -j5
    cp "$d"/obj/_core*.so "$d/python/src/XtX/"
done
