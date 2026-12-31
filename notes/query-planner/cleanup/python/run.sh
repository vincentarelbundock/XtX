# Run from repo root with current compiled Python extension.
set -eu
export PATH="$PWD/python/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
d=notes/query-planner/cleanup/python
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
root=$(mktemp -d)
echo "Results in $root"
for trial in remove layout; do
  dir=$root/$trial
  for tag in before after; do
    mkdir -p "$dir/$tag"
    cp -R python/src/XtX "$dir/$tag/"
    cp python/build/cp314/_core*.so "$dir/$tag/XtX/"
    for change in remove layout; do
      if patch -R -f --dry-run -d "$dir/$tag" -p3 <"$d/$change.patch" >/dev/null; then
        patch -R -f -d "$dir/$tag" -p3 <"$d/$change.patch"
      fi
    done
  done
  patch -f -d "$dir/after" -p3 <"$d/$trial.patch"
  taskset -c 3 python "$d/pair.py" "$dir" "$trial" > "$dir/timing.csv"
  for tag in before after; do
    PYTHONPATH="$dir/$tag:$site" taskset -c 3 python -S "$d/check.py" > "$dir/$tag.log"
  done
  cmp "$dir/before.log" "$dir/after.log"
done
for tag in before after; do
  PYTHONPATH="$root/layout/$tag:$site" taskset -c 3 python -S - <<'PY'
import numpy as np
from XtX._design import quadratic_diagonal
np.seterr(under="raise")
try:
    print(quadratic_diagonal(np.full((2,3),1e-200), np.eye(3)))
except FloatingPointError as e:
    print(e)
PY
done
