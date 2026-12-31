#!/usr/bin/env bash
set -eu
# Start from this directory with a matching pristine Python source tree.
: "${SOURCE:?Set SOURCE to the unmodified python directory}"
d=$(mktemp -d)
path=$(python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
for mode in base observed direct; do
    cp -R "$SOURCE" "$d/$mode"
    if test "$mode" != base; then
        patch -d "$d/$mode" -p1 < "$mode.patch"
    fi
    meson setup "$d/obj-$mode" "$d/$mode" --buildtype=release
    meson compile -C "$d/obj-$mode" -j4
    cp "$d/obj-$mode"/_core*.so "$d/$mode/src/XtX/"
done
run() {
    export PYTHONPATH="$d/$1/src:$d/$1/tests:$path"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 taskset -c 12-15 python -S measure.py "$2"
}
run base base
run observed new
run direct new-second
run base base-second
python compare.py
