# Run at repository root with the project's python/.venv active or available.
set -eu
root=$1
build=$2
d=$root/$build
mkdir -p "$d/lib" "$d/python"
if [ "$build" = base ]; then
    git archive bcdb4323 python/src python/meson.build python/meson.options r | tar x -C "$d"
else
    make sync-check
    cp -r r "$d/"
    cp -r python/src python/meson.build python/meson.options "$d/python/"
fi
export PATH="$PWD/python/.venv/bin:$PATH"
MAKEFLAGS=-j5 R CMD INSTALL --preclean --no-byte-compile --no-docs --no-help -l "$d/lib" "$d/r" >"$d/build.log" 2>&1 & rp=$!
meson setup "$d/obj" "$d/python" --buildtype=release > "$d/meson.log" 2>&1
meson compile -C "$d/obj" -j5 >>"$d/meson.log" 2>&1
cp "$d"/obj/_core*.so "$d/python/src/XtX/"
wait "$rp"
