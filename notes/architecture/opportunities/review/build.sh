set -e
if [[ -n ${XTX_ENV:-} ]]; then source "$XTX_ENV"; fi
root=$PWD
cd $1
make sync >/dev/null
CC=gcc meson setup "$root/build-$1" python >/dev/null
ninja -C "$root/build-$1" -j 4 >"$root/log-$1" 2>&1 || { tail -25 "$root/log-$1";exit 1; }
cp "$root/build-$1"/_core*.so python/src/XtX/
PYTHONPATH=$PWD/python/src:$PYTHONPATH python -S -c 'import XtX;print(XtX._core.__file__)'
if [[ ${PY_ONLY:-0} == 1 ]]; then exit 0; fi
mkdir -p "$root/R-$1"
MAKEFLAGS=-j4 R CMD INSTALL --no-multiarch --no-byte-compile --no-test-load -l "$root/R-$1" r >"$root/rlog-$1" 2>&1 || { tail -10 "$root/rlog-$1";exit 1; }
