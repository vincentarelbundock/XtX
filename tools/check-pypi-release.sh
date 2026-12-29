#!/bin/sh
# Install a published XtX from PyPI into a new environment and run the tests
# against it (CONTRIBUTING.md, Releasing the Python package).
#
#   tools/check-pypi-release.sh <version> [python version]
#
# The tests run from a temporary directory, so that `import XtX` finds the
# installed package, not python/src. Needs uv.
set -eu

version=${1:?usage: tools/check-pypi-release.sh <version> [python version]}
python=${2:-3.13}
root=$(cd "$(dirname "$0")/.." && pwd)

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
uv venv -q --python "$python" "$tmp/venv"
py="$tmp/venv/bin/python"
pip() { uv pip "$@" --python "$py" --no-cache; }

pip install "XtX[formula]==$version"
pip install pytest pytest-xdist polars pyarrow "duckdb>=2; python_version >= '3.11'" "pyfixest>=0.70; python_version >= '3.11'"
pip check

cd "$tmp"
"$py" -c "import XtX; print('XtX', XtX.__version__, 'from', XtX.__file__); assert XtX.__version__ == '$version'"
"$py" -c "from XtX import _core; n = _core.max_threads(); print('OpenMP threads:', n); assert n > 1"
"$py" -m pytest -ra -n auto "$root/python/tests"
