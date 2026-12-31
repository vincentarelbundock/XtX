# Ordinary arrays and planner speed

GitHub [#38](https://github.com/vincentarelbundock/XtX/issues/38) and Kata s8qy. The comparison is with the local in-memory planner immediately before these changes, including the earlier Gram work. [Reverse patch](baseline.patch) reconstructs its production sources in a temporary directory.

## What changed

The first example in #38 now produces the same three steps on ordinary double matrices in both packages. A panel shares the Gram diagonal and response, a second pass streams the prediction diagonal, and collection returns the three vectors or matrices. Neither square intermediate survives. Returning the full Gram instead retains the original host product. Its diagonal can be read from that result. The planner can still decline an unsafe numerical transformation.

* [R](../../../r/R/graph_dense.R) captures positional calls to ordinary crossprod and conformable matrix products including X %*% V %*% t(X). This requires unclassed, nonempty doubles and default matprod. Extended calls, masks, unsupported types and other matprod settings retain host paths. [Tests](../../../r/inst/tinytest/test_graph_plain.R) include dimnames, selections, rebinding, nonfinite inputs and live products.
* [Python](../../../python/src/XtX/_graph.py) requires the existing out.input(A) before arithmetic. Plain NumPy arrays cannot intercept their own operations through a context manager. Contiguous native float64 inputs can act as designs while remaining ordinary operands elsewhere. [Tests](../../../python/tests/test_graph_plain_arrays.py) cover both layouts, mutation, dtype, warnings, shape changes and fallback. This does not implement arbitrary NumPy expressions or add general weighted, solve or reduction recognition for plain inputs.
* The shared [tile code](../../../c/src/tiles.c) borrows eligible dense inputs with the appropriate leading dimensions and transpose flags. A writable work panel is still necessary for some operations. [Pointer checks](../plain-probe/direct.csv) found zero foreign input pointers at instrumented Python BLAS calls. This checks XtX packing only. BLAS may use internal workspace. R passes column-major buffers directly, with allocation checks below.

## Timings and memory

The issue's three outputs on 3,000 × 32 doubles, one XtX worker, in milliseconds. The wrapped column uses an already constructed design. Absolute measurements on the shared machine vary.

| Host | Eager | Ordinary captured | Wrapped | Extra resident MiB eager → captured |
|---|---:|---:|---:|---:|
| R | 16.85 | 1.26 | 0.75 | 70.22 → 0.36 |
| NumPy F | 15.71 | 0.30 | 0.30 | 69.42 → 0.01 |
| NumPy C | 16.51 | 0.37 | 0.31 | 69.42 → 0.29 |

All 72 [Python](new/python.csv) and [R](new/r.csv) ordinary, eager and wrapped measurements include output checks. The savings depend on avoiding large products. A 16 × 4 block adds about 0.44 ms in R and 0.04 ms in Python. Inputs with 32 rows and 1,536 columns still need the expensive multiplication by V. Four workers can lose time there.

For a 500 × 2,048 input, full Gram output alone needs 32 MiB. [Rprofmem](new/memory-r.csv) reported a largest allocation of 33,554,480 bytes for both eager and captured results. For just the diagonal it reported at most 16,440 bytes after removing two input-sized temporaries. [Python tracemalloc](new/memory-python.csv) likewise shows approximately 32 MiB for either full path and under 24 KiB for the diagonal. The RSS sampler includes the process and native memory but can miss short allocations. Rprofmem measures individual R allocations and tracemalloc covers Python-visible allocations.

### Full Gram alone

These are independent timings on the new build. Ratios divide captured wall time by eager wall time, with each pair using the same BLAS configuration. The two worker settings control XtX, with OPENBLAS_NUM_THREADS=1. A host product can bypass XtX parallelism entirely.

| Shape | R, 1 / 4 | NumPy F, 1 / 4 | NumPy C, 1 / 4 |
|---|---:|---:|---:|
| 32,768 × 32 | 1.26 / 1.50 | 1.07 / 1.07 | 1.08 / 1.06 |
| 16,384 × 128 | 1.06 / 1.23 | 1.02 / 1.02 | 1.02 / 1.02 |
| 1,024 × 1,024 | 1.02 / 1.03 | 1.01 / 1.01 | 1.00 / 1.01 |

Parity is close on the expensive square case. The R overhead on tall designs remains material. No size cutoff was added. See [base](base/) and [new](new/) full CSV files for all six shapes. Timings are microseconds, medians of nine randomized batches. Capture records an unrequested graph, plan reuses request flags, validate measures a separate range scan and alloc measures host output creation. The full path uses no extra XtX range scan. The kernel probe uses preallocated NumPy matmul or R DSYRK plus mirroring. Host validation and BLAS internals remain in eager timings. Columns measured in isolation cannot be added. The old R block executed eagerly, so capture and plan are missing there.

## Planner investigations

1. [R identity registration](r.md) cut recording 80 separate equal responses with 100,003 rows from 33.16 to 2.39 ms. Distinct equal vectors now occupy distinct slots. Scalar values still share with type and signed-zero checks.
2. R axes are lazy. Python reads ndarray headers when planning. Neither registration nor graph conversion needs payload equality.
3. [Python flat records](python.md) and cached R conversion avoid rebuilding records during retries. Mutable state and numerical eligibility are checked again.
4. The [native builder](builder.csv) prototype saved about 16 ns per node over flat Python at 1,024 nodes. That saving excludes host object management. Keep the simpler flat representation.
5. [C indexes](c.md) improved independently weighted Grams at 1,024 nodes from 20.1 ms to 0.083 ms. Identical repeated Grams cost about 13 µs more. Three million differential graphs matched, including retries. Five million sanitizer cases passed.
6. [Batch experiment](batch-new.csv) using [two native products](batch.c) and one reusable residual vector for 32 scores on 32,768 × 32 doubles took 6.80 ms against 6.93 ms with separate native calls and 8.07 ms with fresh scratch per score in the same batch. The full graph took 28.01 ms. This isolated loop lacks general scheduling, names, fallback and warning semantics. Only the native variants isolate batching. Keep the result for future shared execution work without introducing a score-specific path.
7. [Structural replay](reuse.py) cached only a pure C plan keyed by graph, state and input descriptors. Rebinding, mutation, changed dimensions and roots, dtype and NaN fallback are exercised. All 12 warm iterations hit. [Current results](reuse-new.csv) for 4,096 × 16 with one worker were 77.4 µs fresh, 80.3 cold and 78.5 warm per iteration. Across all six cases warm calls failed to beat fresh calls consistently. Retain graph-local reuse only. [Earlier cache](reuse-base.csv) and [batch](batch-base.csv) measurements are included for comparison.

## Regression checks

The first [two sweeps](sweep.csv) ran builds separately while workers were active. Even operations outside the graph slowed substantially. For the [paired results](results.csv), two long-lived processes alternated complete workloads on the same CPUs. The second round reversed order. Each workload uses seven timed batches, a separate RSS pass, then five instrumented runs. Times include host overhead. Recording measures node creation and planning includes conversion and instruction decoding. Neither includes all frontend parsing. A median across cases weights each case equally.

| Host and workload | Recording µs before → after | Planning µs before → after | Median end-to-end ratio |
|---|---:|---:|---:|
| R, all 150 | 189.6 → 179.3 | 35.4 → 22.5 | 1.002 |
| R, long graphs | 2315.5 → 1725.9 | 67.4 → 46.7 | 0.969 |
| Python, all 150 | 28.4 → 22.5 | 11.1 → 10.3 | 0.998 |
| Python, long graphs | 187.5 → 136.9 | 36.2 → 24.5 | 0.944 |

All 300 cases agreed on output checks and instruction sequences across both builds. On the larger inputs the median ratios were 1.003 in R and 1.015 in Python. This gives no evidence for a large general end-to-end gain. Some workloads are dominated by numerical work. In particular, R's eligible group and Python's fallback group were slower in this sweep.

### A regression caught by the controls

The [focused repeat](repeat.csv) covered the families containing every case that was over 10% slower in both rounds and added more than 0.25 ms on average. These criteria select diagnostic reruns only. The older R formula design with a weighted Gram diagonal was repeatedly slower across all four large shape and worker combinations, by 39–66%. The initial direct-input implementation used a variable stride even on packed columns. GCC at -O2 lost vectorization of the four independent sums.

The final version dispatches by actual memory layout outside that loop. Packed and F-order columns have constant unit stride. GCC reports vectorization again. The broad sweep and plain timings above predate this last loop change. [Two new paired rounds](fixed.csv) cover the three affected reduction workloads in both languages. To reduce timing noise, the [R follow-up](panel-idle.csv) alternates processes after every four executions, 24 batches per build with the test jobs stopped. The four large numeric ratios are 0.977, 1.058, 0.983 and 0.972. Integer ratios range from 0.993 to 1.042 and borrowed dense panels from 0.796 to 0.865. See also the [concurrent run](panel.csv). Small fluctuations and individual slow cases remain. These measurements rule out the consistent large slowdown seen here, without a general guarantee for other machines.

## Replay

From the repository root on Linux with the project Python environment, R dependencies and CPUs 0–15 available, use the following commands. Adjust CPU affinity for the machine. The script builds isolated packages and helper libraries in a fresh directory. It replays the final version against the earlier sources. To reconstruct the intermediate loop in a separate copy, first build the baseline, then apply [this patch](pre-vectorization.patch), sync the core and rebuild the candidate. See the linked host and C reports for isolated probes. The Python pointer probe builds its own instrumented copy.

```sh
root=$(mktemp -d)
bash notes/query-planner/speed/replay.sh "$root"
python3 notes/query-planner/speed/summarize.py notes/query-planner/speed/repeat.csv
PATH="$PWD/python/.venv/bin:$PATH" python/.venv/bin/python notes/query-planner/plain-probe/direct.py
make sync-check
make fuzz-plan
```

The final package tests passed 27,611 R checks and 3,294 Python tests (462 skipped, 16 warnings). The independent in-memory comparison agreed on all 1,900 results across 50 seeds.

## Follow-up on full R products

The [second R investigation](terminal/README.md) separates fixed recording costs from numerical work. Two prototypes reduced overhead. Neither was adopted. The faster one depended on expression syntax, and the other required several places to understand partially recorded graphs.
