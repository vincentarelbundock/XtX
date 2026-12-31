# Ordinary NumPy row programs

The production candidate uses the shared C row-scale operation for a deferred operand times an ordinary matrix in either order. A bare NumPy vector still weights columns. The C compiler proves that a compiled weight is double with shape (n, 1) before using it for row scaling. A deferred response can now reach the same row compiler as the existing prebuilt design. On decline, host multiplication reads the original input. Unsupported calls to .values on ndarrays retain the host error.

The original [pilot](../README.md) used a benchmark-only interpretation of multiplication. The new [tests](../../../../python/tests/test_graph_weighted_arrays.py) check actual C execution, both layouts, singleton dimensions, gradient only, retained fitted values, diagonal and loss, column-to-vector and vector-to-column reshape, forced decline, unsafe inputs, already evaluated columns, wrong-size weights, outer broadcasting and a requested weighted matrix. Only exact inferred-length view forms are recognized. Other reshape arguments keep their existing host behavior.

## Fits

[Full fit measurements](fits.csv) used the same initialization, solve, Newton update, absolute step convergence rule and probability calculation in all three modes. Each of 20 settings ran one warm-up and five shuffled repetitions per mode. Iteration counts agreed exactly and coefficients and final probabilities agreed to atol 1e-10 and rtol 1e-8. Times include capture, execution, solve, convergence and final probability evaluation, excluding data and design construction. Threads control XtX. OpenBLAS was pinned to one thread. The machine was shared.

| Input | Workers | Eager ms | Ordinary block ms | Prebuilt design ms |
|---|---:|---:|---:|---:|
| 1,000 × 8 C | 1 | 0.11 | 0.36 | 0.32 |
| 100,000 × 8 F | 4 | 7.37 | 10.08 | 10.05 |
| 20,000 × 32 F | 1 | 7.51 | 8.49 | 8.35 |
| 20,000 × 128 C | 1 | 90.49 | 53.99 | 56.44 |
| 4,000 × 512 C | 4 | 322.89 | 135.31 | 132.22 |

The narrow regressions against eager operations apply to both types of block. The 100,000 × 8 F cases added 1.94–2.71 ms per fit. Profile the shared tile's range scans, packing and weighted updates before considering any scheduling change. Capturing an extra response should not imply a threshold for the number of columns. These results establish no universal advantage and do not measure structured inputs.

## Replay

Run with an up-to-date editable Python build from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
taskset -c 4-7 python/.venv/bin/python notes/query-planner/18xk/python/fits.py
python/.venv/bin/python -m pytest -q python/tests/test_graph*.py python/tests/test_fuse*.py python/tests/test_plans.py
```
