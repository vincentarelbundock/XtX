# Build an archived baseline and the same baseline with the QR changes alone.
set -eu
root=$PWD
export PATH="$root/python/.venv/bin:$PATH"
work=$1
for mode in old new; do
    mkdir -p "$work/$mode/lib"
    git archive 59d5eb00 r python/src python/meson.build python/meson.options | tar -x -C "$work/$mode"
    (
        cd "$work/$mode"
        if [ "$mode" = new ]; then
            cp "$root/c/src/chol.c" r/src/core/
            cp "$root/c/src/chol.c" python/src/XtX/core/
            cp "$root/r/R/qr.R" "$root/r/R/primitives_lookup.R" r/R/
            cp "$root/python/src/XtX/_qr.py" python/src/XtX/
        fi
        meson setup obj python --buildtype=release
        meson compile -C obj
        cp obj/_core*.so python/src/XtX/
        R CMD INSTALL --no-multiarch --no-docs -l "$PWD/lib" r
    )
done
