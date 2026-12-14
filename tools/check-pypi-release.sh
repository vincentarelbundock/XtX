#!/bin/sh
# Install a published XtX from TestPyPI or PyPI into a new environment and
# run the tests against it (CONTRIBUTING.md, Releasing the Python package).
#
#   tools/check-pypi-release.sh <version> [testpypi|pypi] [python version]
#
# From TestPyPI, only XtX itself comes from there: anyone can upload any name
# to TestPyPI, so its dependencies, and the test tools, come from PyPI. The
# tests run from a temporary directory, so that `import XtX` finds the
# installed package, not python/src. Needs uv.
set -eu

usage="usage: tools/check-pypi-release.sh <version> [testpypi|pypi] [python version]"
version=${1:?$usage}
index=${2:-testpypi}
python=${3:-3.13}
root=$(cd "$(dirname "$0")/.." && pwd)

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
uv venv -q --python "$python" "$tmp/venv"
py="$tmp/venv/bin/python"
pip() { uv pip "$@" --python "$py" --no-cache; }

case $index in
  testpypi)
    pip install --no-deps --index-url https://test.pypi.org/simple/ "XtX==$version"
    # its dependencies, from its metadata, from PyPI (the extras' are left out)
    "$py" -c "import importlib.metadata as m; print('\n'.join(m.requires('XtX') or []))" > "$tmp/requires.txt"
    pip install -r "$tmp/requires.txt"
    ;;
  pypi)
    pip install "XtX==$version"
    ;;
  *)
    echo "$usage" >&2
    exit 2
    ;;
esac
pip install pytest pytest-xdist polars pyarrow "duckdb>=2; python_version >= '3.11'"
pip check

cd "$tmp"
"$py" -c "import XtX; print('XtX', XtX.__version__, 'from', XtX.__file__); assert XtX.__version__ == '$version'"
"$py" -c "from XtX import _core; n = _core.max_threads(); print('OpenMP threads:', n); assert n > 1"
"$py" -m pytest -ra -n auto "$root/python/tests"
