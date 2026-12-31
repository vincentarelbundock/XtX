# Kata 18xk feasibility probe

See [final integration and measurements](integration.md) for the implemented version.
The existing C row program can compute all three outputs of the dense logistic example. Extend capture and shape tracking before adding any numerical kernel. These two process-local experiments only handle the exact unnamed, finite double expressions in the issue. They deliberately omit general guards. Do not install these patches.

## Evidence

[Python](python.csv) and [R](r.csv) report milliseconds including capture, evaluation and collection. Medians of nine shuffled repetitions per shape and worker count, one OpenBLAS thread, prebuilt design controls. Trials check numerical agreement with eager execution. R also checks trial dimensions. Both processes ran concurrently on disjoint CPU sets.

| Matrix | Host | Plain → trial, one worker | Plain → trial, four workers |
|---|---|---:|---:|
| 100,000 × 8 | R | 5.61 → 2.86 | 3.91 → 2.45 |
| 100,000 × 8 | NumPy F | 1.55 → 1.85 | 1.49 → 1.41 |
| 20,000 × 128 | R | 16.85 → 8.81 | 14.51 → 5.88 |
| 20,000 × 128 | NumPy C | 15.75 → 9.63 | 16.48 → 5.80 |
| 4,000 × 512 | R | 19.30 → 13.46 | 17.25 → 12.54 |
| 4,000 × 512 | NumPy F | 35.20 → 20.07 | 35.09 → 12.34 |

R design controls at 20,000 × 128 with one worker took 9.57 ms without drop and 21.01 ms with drop. The former executed a row program. The latter issued separate calls with a 20,000 KiB allocation. The explicit weight control took 9.36 ms. At 1,000 × 8, R's ordinary trial added 0.15 ms versus today's block. NumPy's narrow single-worker regressions at 100,000 × 8 in both layouts warrant profiling before adoption.

Each of 30 trials recorded only rows and collect and observed one successful native tile invocation via the host binding. The original Python graph actually materialized the weighted array in a host multiply. At 20,000 × 128, one worker, Python C-order tracemalloc peak fell from 20,540 to 292 KiB and R's largest individual Rprofmem allocation fell from 20,000 to 512 KiB. Neither measures all native workspace. One invocation does not imply one physical read. Validation may scan inputs separately, and Hessian accumulation uses a private writable panel.

## General implementation

1. [R capture](../../../r/R/graph_dense.R) currently requires a square RHS for a plain left product and an eager double RHS for crossprod. Admit a vector predictor and deferred response. At record time give the matrix in the weighting multiply the same design ID as the cross-product operand, retaining original arguments for fallback. Check object identity before querying dimensions. An initial trial called is.matrix on a graph node, which forced the expression via is.matrix.xtx_graph_node and produced an extra plan before rows. Testing for a bare object first removed that pass.
2. [Python lowering](../../../python/src/XtX/_plan.py) handles the predictor already. Extend _array_product for a deferred RHS and lower multiplication on the explicit column weight edge. Retain access to the original array if a tile declines. [Node.run](../../../python/src/XtX/_graph.py) currently restores skipped input nodes only for matmul. Test both failed fusion and independently returned weighted products.
3. [C planning](../../../c/src/plan.c) already has split, gram, compile and row_program. Add rank-preserving arithmetic metadata and explicit vector or column views. Compute R predictor rank as two when emitting eta and track rank per use through drop. Remove the late blanket propagation of rank two in row_program once equivalent rank handling exists. The R trial's SAME alias and output repair only demonstrate performance. They are incorrect in general. Require a length-n vector for R row scaling, and an n × 1 column for NumPy. A length-p NumPy vector weights columns, even for square matrices. An n × 1 R matrix times n × p may error. Verify singleton cases, names, reshape order and shape mutation. Preserve host behavior whenever the proof fails.
4. Preserve IEEE behavior. For example with X = 1e-200 and w = 1e-200, the written w * X can underflow before a later product. A square-root-weighted symmetric update changes rounding. Exercise cancellation, negative weights, overflow, warnings and fallback. Test separately returned aliases and live outputs, including plain R dimnames, before generalizing.

Still required for acceptance are full fits with the same solver, integer and mixed designs, alternative output subsets, losses, reshape and refusal tests, explicit traversal instrumentation, native peak memory and phase timing. No production code or Kata status was changed.

## Replay

Run from repository root with the isolated builds from [speed](../speed/README.md). Adjust CPU affinity to local availability.

```sh
root=/tmp/xtx38
d=notes/query-planner/18xk
py=python/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
export R_LIBS=$root/new/lib
export PYTHONPATH=$root/new/python/src:$($py -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
taskset -c 0-3 Rscript "$d/probe.R" > /tmp/18xk-r.csv &
taskset -c 4-7 "$py" -S "$d/probe.py" > /tmp/18xk-python.csv
wait
```
