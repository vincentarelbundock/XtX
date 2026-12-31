"""Verify BLAS pointer identity on a temporary instrumented Python build.

Run from the repository root with python/.venv/bin/python and Meson on PATH.
The extension exports only counters in the temporary copy. Use one worker.
"""
import csv
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile


def build():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "python"
        obj = Path(tmp) / "obj"
        shutil.copytree("python/src", src / "src")
        for item in Path("python").glob("meson.*"):
            shutil.copy(item, src)
        package = src / "src/XtX"
        for item in [*Path("c/src").glob("*.c"), *Path("c/include").glob("*.h")]:
            shutil.copy(item, package / "core")
        path = package / "_core.c"
        text = path.read_text().replace("void xtx_dgemm(", """
__attribute__((visibility("default"))) uintptr_t start_x, end_x, start_v, calls, copied;
static void record_x(const double *a) {
    calls++;
    copied += (uintptr_t)a < start_x || (uintptr_t)a >= end_x;
}
void xtx_dgemm(""")
        text = text.replace("    blas_dgemv((char *) trans,", """    record_x(A);
    blas_dgemv((char *) trans,""")
        text = text.replace("    blas_dgemm((char *) transa,", """    record_x(A);
    copied += (uintptr_t)B != start_v;
    blas_dgemm((char *) transa,""")
        path.write_text(text)
        subprocess.run(["meson", "setup", obj, src, "--buildtype=release"], check=True, stdout=sys.stderr)
        subprocess.run(["meson", "compile", "-C", obj, "-j4"], check=True, stdout=sys.stderr)
        shutil.copy(next(obj.glob("_core*.so")), package)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   PYTHONPATH=os.pathsep.join([str(src / "src"), sysconfig.get_path("purelib")]))
        subprocess.run([sys.executable, "-S", __file__, "check"], env=env, check=True)


def check():
    import numpy as np
    import XtX
    from XtX import _core
    from XtX._plan import KIND

    lib = ctypes.CDLL(_core.__file__)
    start, end, coef, calls, copied = [ctypes.c_size_t.in_dll(lib, k) for k in
                                      ["start_x", "end_x", "start_v", "calls", "copied"]]
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["path", "n", "p", "x_order", "v_order", "panel_dgemv", "stream_dgemm", "foreign_pointers"])
    rng = np.random.default_rng(515)
    for n, p in [(19, 1), (1, 19), (3000, 32), (65537, 16), (128, 768), (385, 385)]:
        for xo in ("C", "F"):
            x = np.array(rng.normal(size=(n, p)), order=xo)
            y = rng.normal(size=n)
            start.value, end.value = x.ctypes.data, x.ctypes.data + x.nbytes
            for vo in ("C", "F"):
                v = np.array(rng.normal(size=(p, p)), order=vo)
                coef.value, calls.value, copied.value = v.ctypes.data, 0, 0
                panel = np.array([[KIND["cross"], KIND["gram_diagonal"]], [0, -1]], dtype=np.intc)
                score, squares = _core.tile_expr(x, None, np.array([[2, 0, -1]], dtype=np.intc),
                                                 (y,), -1, -1, -1, 1, panel)
                mv = calls.value
                q = _core.dense_quad(x, v, 1)
                mm = calls.value - mv
                assert mv and mm and not copied.value
                np.testing.assert_allclose(score, x.T @ y, atol=1e-9)
                np.testing.assert_allclose(squares, np.sum(x*x, axis=0), atol=1e-9)
                np.testing.assert_allclose(q, np.sum((x @ v)*x, axis=1), atol=1e-9)
                output.writerow(["kernel", n, p, xo, vo, mv, mm, copied.value])
                # Keep the eager reference affordable if a future build
                # regresses and unexpectedly materializes a full matrix.
                if n > 3000 or n == 1 or p == 1:
                    continue
                calls.value = copied.value = 0
                with XtX.design_fuse() as out:
                    X = out.input(x)
                    out.output(score=X.T @ y, squares=np.diag(X.T @ X), variances=np.diag(X @ v @ X.T))
                assert calls.value == mv + mm and not copied.value
                for key, ref in [("squares", squares), ("score", score), ("variances", q)]:
                    np.testing.assert_allclose(out[key], ref, atol=1e-9)
                output.writerow(["graph", n, p, xo, vo, mv, mm, copied.value])


if __name__ == "__main__":
    check() if len(sys.argv) > 1 else build()
